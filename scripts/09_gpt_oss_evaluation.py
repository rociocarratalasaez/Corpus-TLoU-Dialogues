"""Four GPT-OSS evaluations with fixed protocol, row journals, and provenance."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import gpt_oss_runtime as runtime
from prediction_scoring import PARSER_VERSION, TASK_LABELS, parse_prediction, score_predictions


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def shared_evaluator():
    spec = importlib.util.spec_from_file_location("shared_evaluation", Path(__file__).with_name("03_open_models_zero_shot.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset_inventory(data_dir, manifest, shared):
    expected = {Path(name).name: checksum for checksum, name in
                (line.split() for line in manifest.read_text().splitlines() if line.strip())}
    inventory = {}
    for task in ("polarity", "emotion"):
        for split, count in (("train", 1455), ("val", 313), ("test", 309)):
            name = f"{split}_{task}.jsonl"
            checksum = digest(data_dir / name)
            records = shared.load_records(str(data_dir), split, task)
            if checksum != expected[name] or len(records) != count:
                raise ValueError(f"Dataset does not match the article: {name}")
            if any(shared.extract_text_and_label(r)[1] not in TASK_LABELS[task] for r in records):
                raise ValueError(f"Unexpected gold label: {name}")
            inventory[name] = {"sha256": checksum, "rows": count}
    return inventory


def messages_for(system, text, example=None):
    messages = [{"role": "system", "content": system}]
    if example:
        messages.extend([{"role": "user", "content": example["text"]},
                         {"role": "assistant", "content": example["label"]}])
    messages.append({"role": "user", "content": text})
    return messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--data_manifest", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.run_dir / "evaluation_audit.json"
    if audit_path.exists():
        raise FileExistsError("Use a new run directory; existing experiments are never overwritten")
    shared = shared_evaluator()
    inventory = dataset_inventory(args.data_dir, args.data_manifest, shared)
    examples = {task: shared.select_one_shot_example(str(args.data_dir), task, 42)
                for task in ("polarity", "emotion")}
    if any(e["index"] != 1309 or e["text"] != "I look good." for e in examples.values()):
        raise ValueError("One-shot example differs from the article")
    systems = {"polarity": shared.POLARITY_SYSTEM, "emotion": shared.EMOTION_SYSTEM}
    audit = {
        "status": "preparing", "started_at": now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "model_id": runtime.MODEL_ID, "revision": runtime.REVISION,
        "datasets": inventory, "parser_version": PARSER_VERSION, "dry_run": args.dry_run,
        "system_prompts": systems, "one_shot_examples": examples, "example_seed": 42,
        "protocol": {"max_new_tokens": runtime.MAX_NEW_TOKENS, "reasoning_effort": runtime.REASONING_EFFORT,
                     "do_sample": False, "batch_size": 1, "seed": 42,
                     "scored_channel": "complete final only", "stop": "assistant turn end only",
                     "tokenization": "native template, add_special_tokens=False, no truncation",
                     "invalid_policy": "keep all 309 rows; missing/incomplete/invalid finals count as errors",
                     "retries": 0, "comparison_note": "2048 total output tokens and low reasoning differ from prior 20-token runs"},
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in (
            "gpt_oss_runtime.py", "09_gpt_oss_evaluation.py", "03_open_models_zero_shot.py", "prediction_scoring.py")},
        "runs": [],
    }
    save_json(audit_path, audit)
    try:
        if not args.dry_run:
            import torch
            torch.manual_seed(42)
            print("Loading pinned GPT-OSS checkpoint on two GPUs in FP16", flush=True)
            model, tokenizer, metadata = runtime.load_model()
            audit["model_loading"] = metadata
            audit["status"] = "checking_generation"
            save_json(audit_path, audit)
            print("Model loaded; checking a completed final answer", flush=True)
            audit["smoke"] = runtime.smoke_check(model, tokenizer)
            save_json(audit_path, audit)
            print("Completed final-answer OK smoke passed", flush=True)
            # Check format on training data only, never tune against held-out labels.
            preflight = []
            for shots in (0, 1):
                for task in ("polarity", "emotion"):
                    text, _ = shared.extract_text_and_label(shared.load_records(str(args.data_dir), "train", task)[0])
                    result = runtime.generate(model, tokenizer, messages_for(systems[task], text, examples[task] if shots else None))
                    parsed = parse_prediction(result["final"], TASK_LABELS[task])
                    preflight.append({"task": task, "shots": shots, "train_index": 0, **result})
                    if result["final_status"] != "complete" or parsed.status != "valid":
                        audit["preflight"] = preflight
                        raise RuntimeError(f"Training-only format check failed for {task}, shots={shots}")
                    print(f"Training-only format check passed: {task}, shots={shots}, tokens={result['generated_tokens']}", flush=True)
            audit["preflight"] = preflight
            print("Smoke and all four training-only format checks passed", flush=True)
        audit["status"] = "evaluating"
        save_json(audit_path, audit)
        for shots in (0, 1):
            for task in ("polarity", "emotion"):
                dataset_inventory(args.data_dir, args.data_manifest, shared)
                regime = "one_shot" if shots else "zero_shot"
                example = examples[task] if shots else None
                directory = args.run_dir / "results" / f"open_models_{regime}"
                directory.mkdir(parents=True, exist_ok=True)
                stem = f"gptoss20b_{regime}_{task}"
                journal = directory / f"{stem}.raw.jsonl"
                output = directory / f"{stem}.csv"
                started = now()
                records = shared.load_records(str(args.data_dir), "test", task)
                rows = []
                status_counts = Counter()
                with journal.open("x", encoding="utf-8") as raw_file:
                    for idx, record in enumerate(records):
                        text, gold = shared.extract_text_and_label(record)
                        if args.dry_run:
                            result = {"final": "DRY_RUN", "final_status": "dry_run", "generated_tokens": 0,
                                      "hit_token_limit": False, "elapsed_seconds": 0}
                        else:
                            result = runtime.generate(model, tokenizer, messages_for(systems[task], text, example))
                        parsed = parse_prediction(result["final"], TASK_LABELS[task])
                        row = {
                            "Index": idx, "MESSAGE": text, "TRUE_LABEL": gold,
                            "PRED_RAW": result["final"], "PREDICTION": parsed.label,
                            "PREDICTION_STATUS": parsed.status, "PARSER_VERSION": PARSER_VERSION,
                            "IS_CORRECT": int(parsed.label == gold), "SHOT_COUNT": shots,
                            "EXAMPLE_TRAIN_INDEX": example["index"] if example else "",
                            "EXAMPLE_TEXT": example["text"] if example else "",
                            "EXAMPLE_LABEL": example["label"] if example else "",
                            "IS_DRY_RUN": int(args.dry_run), "FINAL_STATUS": result["final_status"],
                            "GENERATED_TOKENS": result["generated_tokens"],
                            "HIT_TOKEN_LIMIT": int(result["hit_token_limit"]),
                        }
                        raw_file.write(json.dumps({"row": row, "generation": result}, ensure_ascii=False) + "\n")
                        raw_file.flush()
                        os.fsync(raw_file.fileno())
                        rows.append(row)
                        status_counts[result["final_status"]] += 1
                        if (idx + 1) % 10 == 0 or idx == 0 or idx + 1 == len(records):
                            audit["progress"] = {"task": task, "regime": regime, "rows": idx + 1,
                                                 "total": len(records), "updated_at": now(),
                                                 "final_status_counts": dict(status_counts)}
                            save_json(audit_path, audit)
                            print(f"{regime} {task}: {idx + 1}/{len(records)}; finals={dict(status_counts)}", flush=True)
                if [(r["MESSAGE"], r["TRUE_LABEL"]) for r in rows] != [shared.extract_text_and_label(r) for r in records]:
                    raise ValueError("Output rows do not match the held-out test")
                with output.with_suffix(".csv.tmp").open("x", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                output.with_suffix(".csv.tmp").replace(output)
                run = {"task": task, "regime": regime, "rows": len(rows), "started_at": started,
                       "finished_at": now(), "csv": str(output), "sha256": digest(output),
                       "raw_journal_sha256": digest(journal), "dry_run": args.dry_run,
                       "final_status_counts": dict(status_counts),
                       "token_limit_count": sum(r["HIT_TOKEN_LIMIT"] for r in rows)}
                if not args.dry_run:
                    run["metrics"] = score_predictions([r["TRUE_LABEL"] for r in rows], [r["PREDICTION"] for r in rows], TASK_LABELS[task])
                save_json(output.with_suffix(".csv.metadata.json"), {**run, "protocol": audit["protocol"],
                          "parser_version": PARSER_VERSION, "audit": str(audit_path)})
                audit["runs"].append(run)
                save_json(audit_path, audit)
        audit["status"] = "dry_run" if args.dry_run else "completed"
        audit["finished_at"] = now()
        save_json(audit_path, audit)
    except Exception as error:
        audit["status"] = "failed"
        audit["error"] = f"{type(error).__name__}: {error}"
        audit["finished_at"] = now()
        save_json(audit_path, audit)
        raise


if __name__ == "__main__":
    main()
