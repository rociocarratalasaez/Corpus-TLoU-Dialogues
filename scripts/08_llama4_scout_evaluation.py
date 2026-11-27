"""Run all four Scout prompting conditions with the shared evaluation protocol."""

import argparse
import hashlib
import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from prediction_scoring import PARSER_VERSION, TASK_LABELS, parse_prediction, score_predictions


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_datasets(data_dir, manifest, evaluation):
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, filename = line.split()
        expected[Path(filename).name] = checksum
    inventory = {}
    for task in ("polarity", "emotion"):
        for split, count in (("train", 1455), ("val", 313), ("test", 309)):
            filename = f"{split}_{task}.jsonl"
            checksum = digest(data_dir / filename)
            if checksum != expected[filename]:
                raise ValueError(f"Dataset differs from the audited study: {filename}")
            records = evaluation.load_records(str(data_dir), split, task)
            if len(records) != count:
                raise ValueError(f"Unexpected record count: {filename}")
            if any(evaluation.extract_text_and_label(record)[1] not in TASK_LABELS[task] for record in records):
                raise ValueError(f"Unexpected label in {filename}")
            inventory[filename] = {"sha256": checksum, "rows": count}
    return inventory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--data_manifest", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--reference_smoke", type=Path, required=True)
    parser.add_argument("--publish_dir", type=Path)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    pd.options.mode.string_storage = "python"
    evaluation = load_script("03_open_models_zero_shot.py", "open_evaluation")
    scout = load_script("07_llama4_scout_smoke.py", "scout_loader")
    reference = json.loads(args.reference_smoke.read_text(encoding="utf-8"))
    if reference["status"] != "ok" or reference["response"] != "OK" or reference["model_id"] != scout.DEFAULT_MODEL_ID:
        raise ValueError("A successful Scout smoke test is required")
    inventory = validate_datasets(args.data_dir, args.data_manifest, evaluation)
    conditions = [(shots, task) for shots in (0, 1) for task in ("polarity", "emotion")]
    for shots, task in conditions:
        regime = "one_shot" if shots else "zero_shot"
        filename = f"llama4scout_{regime}_{task}.csv"
        if (args.run_dir / "results" / f"open_models_{regime}" / filename).exists():
            raise FileExistsError(f"Refusing to overwrite a previous evaluation: {filename}")
        if args.publish_dir and (args.publish_dir / f"open_models_{regime}" / filename).exists():
            raise FileExistsError(f"Published Scout results already exist: {filename}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.run_dir / "evaluation_audit.json"
    audit = {
        "status": "preparing", "started_at": timestamp(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "model_id": scout.DEFAULT_MODEL_ID, "datasets": inventory, "parser_version": PARSER_VERSION,
        "example_seed": 42, "max_new_tokens": 20, "do_sample": False, "batch_size": 1,
        "tokenization": "shared format_prompt + tokenizer default special tokens; no truncation",
        "system_prompts": {"polarity": evaluation.POLARITY_SYSTEM, "emotion": evaluation.EMOTION_SYSTEM},
        "one_shot_examples": {task: evaluation.select_one_shot_example(str(args.data_dir), task, 42)
                              for task in ("polarity", "emotion")},
        "source_sha256": {filename: digest(Path(__file__).with_name(filename)) for filename in (
            "08_llama4_scout_evaluation.py", "03_open_models_zero_shot.py", "07_llama4_scout_smoke.py",
            "llama4_quantized_experts.py", "prediction_scoring.py")},
        "reference_smoke_sha256": digest(args.reference_smoke), "runs": [],
    }
    save_json(audit_path, audit)
    backend = None
    try:
        if not args.dry_run:
            model, processor, model_audit = scout.load_scout_model(
                runtime_model_dir=str(args.run_dir / "runtime_models"), local_files_only=True, expected_gpus=3
            )
            if model_audit["compatibility"]["snapshot_path"] != reference["compatibility"]["snapshot_path"]:
                raise ValueError("Model revision differs from the successful smoke test")
            if model_audit["libraries"] != reference["libraries"]:
                raise ValueError("Runtime libraries differ from the successful smoke test")
            tokenizer = processor.tokenizer
            if not tokenizer.chat_template:
                tokenizer.chat_template = processor.chat_template
            if not tokenizer.chat_template:
                raise ValueError("Scout must use its native chat template, not the generic fallback")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            for shots, task in conditions:
                example = audit["one_shot_examples"][task] if shots else None
                messages = [{"role": "system", "content": audit["system_prompts"][task]}]
                if example:
                    messages.extend([{"role": "user", "content": example["text"]},
                                     {"role": "assistant", "content": example["label"]}])
                messages.append({"role": "user", "content": "Template validation."})
                direct = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                shared = evaluation.format_prompt(tokenizer, audit["system_prompts"][task],
                                                   "Template validation.", "llama4scout", example)
                if direct != shared:
                    raise ValueError("Shared prompt formatter did not use the native Scout template")
            backend = (model, tokenizer)
            audit["model_loading"] = model_audit
            audit["model_loaded_at"] = timestamp()
        audit["status"] = "evaluating"
        save_json(audit_path, audit)
        for shots, task in conditions:
            validate_datasets(args.data_dir, args.data_manifest, evaluation)
            regime = "one_shot" if shots else "zero_shot"
            started = timestamp()
            output = Path(evaluation.run_evaluation(
                "llama4scout", scout.DEFAULT_MODEL_ID, task, str(args.data_dir),
                str(args.run_dir / "results" / f"open_models_{regime}"),
                quantization="4bit", shots=shots, example_seed=42, dry_run=args.dry_run,
                local_files_only=True, inference_backend=backend,
            ))
            frame = pd.read_csv(output, keep_default_na=False)
            expected_rows = [evaluation.extract_text_and_label(record)
                             for record in evaluation.load_records(str(args.data_dir), "test", task)]
            if list(zip(frame["MESSAGE"], frame["TRUE_LABEL"])) != expected_rows:
                raise ValueError("Output rows or order differ from the shared test set")
            parsed = [parse_prediction(raw, TASK_LABELS[task]).label for raw in frame["PRED_RAW"]]
            if parsed != frame["PREDICTION"].tolist():
                raise ValueError("Saved predictions differ from the shared parser")
            run = {"task": task, "regime": regime, "started_at": started, "finished_at": timestamp(),
                   "csv": str(output), "sha256": digest(output), "rows": len(frame), "dry_run": args.dry_run}
            if not args.dry_run:
                run["metrics"] = score_predictions(frame["TRUE_LABEL"], parsed, TASK_LABELS[task])
                import torch

                run["max_cuda_allocated_gib"] = {
                    str(index): torch.cuda.max_memory_allocated(index) / 1024 ** 3
                    for index in range(torch.cuda.device_count())
                }
            metadata_path = output.with_suffix(".csv.metadata.json")
            save_json(metadata_path, {**run, "parser_version": PARSER_VERSION,
                                      "slurm_job_id": audit["slurm_job_id"], "audit": str(audit_path)})
            if args.publish_dir and not args.dry_run:
                destination = args.publish_dir / f"open_models_{regime}"
                destination.mkdir(parents=True, exist_ok=True)
                os.link(metadata_path, destination / metadata_path.name)
                os.link(output, destination / output.name)
            audit["runs"].append(run)
            save_json(audit_path, audit)
        audit["status"] = "dry_run" if args.dry_run else "completed"
        audit["finished_at"] = timestamp()
        save_json(audit_path, audit)
    except Exception as error:
        audit["status"] = "failed"
        audit["error"] = f"{type(error).__name__}: {error}"
        audit["finished_at"] = timestamp()
        save_json(audit_path, audit)
        raise


if __name__ == "__main__":
    main()
