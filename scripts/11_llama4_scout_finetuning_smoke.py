"""Audited Scout feasibility checks, full training and held-out evaluation."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

REVISION = "92f3b1597a195b523d8d9e5700e57e4fbb8f20d3"
LORA_TARGETS = (
    r"^language_model\.model\.layers\.\d+\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|gate_up_proj|down_proj)$"
)
PROTOCOL = {
    "model_id": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "revision": REVISION,
    "num_train_epochs_full_run": 3,
    "expected_full_optimizer_steps": 546,
    "learning_rate": 2e-4,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "effective_batch_size": 8,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_targets": LORA_TARGETS,
    "max_length": 512,
    "packing": False,
    "seed": 42,
    "weight_decay": 0.0,
    "warmup_steps": 0,
    "lr_scheduler_type": "linear",
    "optim": "adamw_torch",
    "loss": "full serialized conversation causal NLL",
    "loss_normalization": "mean microbatch NLL; Trainer divides by actual accumulation steps before backward",
    "router_aux_loss_coef": 0.0,
    "checkpoint_selection_full_run": "final epoch, no test-based selection",
    "base_weights": "double-quantized NF4; FP16 compute",
    "nonquantized_parameters": "PEFT k-bit preparation (FP32)",
    "adapter_precision": "FP32",
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False, "preserve_rng_state": True},
    "training_layers_per_gpu": [10, 14, 14, 10],
    "topology": "one process, four GPUs, model parallelism only",
    "planned_test_protocol": "309 examples; greedy; max_new_tokens=20; label-only-v1; invalid counts as error",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_script(filename):
    spec = importlib.util.spec_from_file_location("scout_loader", Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inventory(data_dir, manifest):
    expected = {Path(name).name: checksum for checksum, name in
                (line.split() for line in manifest.read_text().splitlines() if line.strip())}
    result = {}
    for task in ("emotion", "polarity"):
        for split, count in (("train", 1455), ("val", 313), ("test", 309)):
            name = f"{split}_{task}.jsonl"
            path = data_dir / name
            checksum = digest(path)
            rows = sum(bool(line.strip()) for line in path.read_text().splitlines())
            if checksum != expected[name] or rows != count:
                raise ValueError(f"Shared dataset mismatch: {name}")
            result[name] = {"sha256": checksum, "rows": rows}
    return result


def encode_records(tokenizer, records):
    encoded, lengths = [], []
    for record in records:
        rendered = tokenizer.apply_chat_template(record["messages"], tokenize=False, add_generation_prompt=False)
        tokens = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if not tokens:
            raise ValueError("Empty serialized training example")
        lengths.append(len(tokens))
        tokens = tokens[:PROTOCOL["max_length"]]
        encoded.append({"input_ids": tokens, "attention_mask": [1] * len(tokens)})
    return encoded, lengths


def training_device_map():
    mapping = {
        "vision_model": 0, "multi_modal_projector": 0,
        "language_model.model.embed_tokens": 0,
        "language_model.model.norm": 3, "language_model.model.rotary_emb": 3,
        "language_model.lm_head": 3,
    }
    layer_index = 0
    for device, count in enumerate(PROTOCOL["training_layers_per_gpu"]):
        for _ in range(count):
            mapping[f"language_model.model.layers.{layer_index}"] = device
            layer_index += 1
    if layer_index != 48:
        raise ValueError("The pinned Scout checkpoint requires all 48 decoder layers")
    return mapping


def cuda_memory_snapshot():
    import torch

    result = {}
    for device in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(device)
        result[str(device)] = {
            "allocated_gib": torch.cuda.memory_allocated(device) / 1024**3,
            "reserved_gib": torch.cuda.memory_reserved(device) / 1024**3,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "free_gib": free / 1024**3, "total_gib": total / 1024**3,
        }
    return result


def select_training_examples(encoded, split, full_run):
    if split not in ("train", "val"):
        raise ValueError("Training selection must never use the test split")
    if full_run:
        return list(enumerate(encoded))
    limit = 16 if split == "train" else 2
    return sorted(enumerate(encoded), key=lambda item: len(item[1]["input_ids"]), reverse=True)[:limit]


def validate_smoke_gate(reference_dir, datasets):
    training_path = reference_dir / "smoke_audit.json"
    reload_path = reference_dir / "verify-smoke_audit.json"
    training = json.loads(training_path.read_text())
    reloaded = json.loads(reload_path.read_text())
    for result, stage in ((training, "smoke"), (reloaded, "verify-smoke")):
        if result["status"] != "completed" or result["stage"] != stage:
            raise RuntimeError("Successful smoke training and fresh-process reload are required")
        if result["protocol"] != PROTOCOL or result["datasets"] != datasets:
            raise RuntimeError("Smoke protocol or datasets differ from the full-training request")
        for filename in ("07_llama4_scout_smoke.py", "llama4_quantized_experts.py"):
            if result["source_sha256"][filename] != digest(Path(__file__).with_name(filename)):
                raise RuntimeError(f"Validated Scout loader changed: {filename}")
    if training["slurm_job_id"] != reloaded["slurm_job_id"] or training["completed_optimizer_steps"] != 2:
        raise RuntimeError("Smoke and reload must belong to the same complete two-update run")
    if not all(training["updated_lora_B_nonzero_by_group"].get(group, 0) > 0
               for group in ("self_attn", "experts.linears", "shared_expert")):
        raise RuntimeError("Smoke did not update every intended adapter group")
    if not math.isfinite(reloaded["reload_max_absolute_error"]):
        raise RuntimeError("Invalid adapter reload audit")
    return {"job_id": training["slurm_job_id"], "smoke_sha256": digest(training_path),
            "reload_sha256": digest(reload_path), "peak_allocated_gib": training["peak_allocated_gib"],
            "reload_max_absolute_error": reloaded["reload_max_absolute_error"]}


def make_training_config(output_dir, eos_token, *, use_cpu=False, full_run=False):
    from trl import SFTConfig

    return SFTConfig(
        output_dir=str(output_dir), num_train_epochs=3 if full_run else 1,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=2e-4, weight_decay=0, warmup_steps=0, lr_scheduler_type="linear",
        optim="adamw_torch", seed=42, data_seed=42, fp16=not use_cpu, bf16=False, use_cpu=use_cpu,
        gradient_checkpointing=PROTOCOL["gradient_checkpointing"],
        gradient_checkpointing_kwargs=dict(PROTOCOL["gradient_checkpointing_kwargs"]),
        max_length=512, packing=False,
        completion_only_loss=False, assistant_only_loss=False, loss_type="nll",
        router_aux_loss_coef=PROTOCOL["router_aux_loss_coef"],
        eval_strategy="epoch", save_strategy="epoch" if full_run else "no", save_total_limit=1,
        load_best_model_at_end=False, logging_steps=10 if full_run else 1,
        prediction_loss_only=True,
        report_to="none", dataloader_num_workers=0, max_grad_norm=1.0,
        eos_token=eos_token, dataset_kwargs={"skip_prepare_dataset": True},
    )


def configure_scout_loss(trainer):
    if trainer.compute_loss_func is not None or trainer.label_smoother is not None:
        raise RuntimeError("Scout requires its native causal NLL without a custom loss or label smoothing")
    text_config = trainer.model.config.get_text_config()
    if trainer.aux_loss_enabled or text_config.output_router_logits:
        raise RuntimeError("Scout protocol requires causal NLL without router auxiliary loss")
    trainer.model_accepts_loss_kwargs = False
    return {
        "router_aux_loss_coef": trainer.args.router_aux_loss_coef,
        "aux_loss_enabled": trainer.aux_loss_enabled,
        "output_router_logits": text_config.output_router_logits,
        "model_accepts_loss_kwargs": trainer.model_accepts_loss_kwargs,
        "normalization": PROTOCOL["loss_normalization"],
    }


def configure_scout_loss_scaling(trainer, initial_scale):
    if not math.isfinite(initial_scale) or initial_scale <= 0:
        raise ValueError("FP16 loss scale must be finite and positive")
    scaler = trainer.accelerator.scaler
    if not trainer.args.fp16 or scaler is None or not scaler.is_enabled():
        raise RuntimeError("Explicit loss scaling requires an enabled FP16 GradScaler")
    if trainer.optimizer is not None or trainer.state.global_step != 0:
        raise RuntimeError("Configure loss scaling only before optimizer creation")
    before = dict(scaler.state_dict())
    after = dict(before, scale=float(initial_scale), _growth_tracker=0,
                 growth_interval=max(before["growth_interval"], PROTOCOL["expected_full_optimizer_steps"] + 1))
    scaler.load_state_dict(after)
    if scaler.state_dict() != after:
        raise RuntimeError("GradScaler did not retain the requested loss scale")
    return {"before": before, "configured": after,
            "policy": "conservative initial scale; no growth within the full budget; no skipped updates allowed"}


def build_scout_trainer(model, **kwargs):
    import torch
    from trl import SFTTrainer

    original = {name: (parameter, parameter.detach()) for name, parameter in model.named_parameters()
                if parameter.requires_grad}
    if not original or any("lora_" not in name or parameter.dtype != torch.float32 or parameter.grad is not None
                           for name, (parameter, tensor) in original.items()):
        raise RuntimeError("Scout trainer initialization requires fresh FP32 LoRA parameters")
    trainer = SFTTrainer(model=model, **kwargs)
    if trainer.optimizer is not None:
        raise RuntimeError("Adapter precision must be restored before optimizer initialization")
    current = {name: parameter for name, parameter in trainer.model.named_parameters() if parameter.requires_grad}
    if current.keys() != original.keys() or any(current[name] is not original[name][0] for name in current):
        raise RuntimeError("Trainer changed the trainable parameter set")
    initializer_dtypes = sorted({str(parameter.dtype) for parameter in current.values()})
    restored = 0
    for name, parameter in current.items():
        if parameter.dtype != torch.float32:
            parameter.data = original[name][1].to(device=parameter.device, dtype=torch.float32)
            restored += 1
    if any(parameter.dtype != torch.float32 for parameter in current.values()):
        raise RuntimeError("Trainer must retain FP32 LoRA weights for FP16 gradient scaling")
    return trainer, {
        "trainer_initializer_dtypes": initializer_dtypes,
        "restored_parameter_tensors": restored,
        "final_trainable_dtypes": sorted({str(parameter.dtype) for parameter in current.values()}),
        "strategy": "restore original FP32 adapter tensors before optimizer creation; frozen base unchanged",
    }


def evaluate_adapter(model, tokenizer, args, audit, save):
    import csv
    import torch
    from prediction_scoring import PARSER_VERSION, TASK_LABELS, parse_prediction, score_predictions

    shared = load_script("03_open_models_zero_shot.py")
    system = shared.EMOTION_SYSTEM if args.task == "emotion" else shared.POLARITY_SYSTEM
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "Template validation."}]
    native = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if native != shared.format_prompt(tokenizer, system, "Template validation.", "llama4scout"):
        raise RuntimeError("Evaluation must use the shared prompt and native Scout template")
    records = shared.load_records(str(args.data_dir), "test", args.task)
    if len(records) != 309:
        raise RuntimeError("Expected the complete shared test partition")
    output = args.run_dir / f"llama4scout_finetuned_{args.task}.csv"
    journal = output.with_suffix(".raw.jsonl")
    if output.exists() or journal.exists():
        raise FileExistsError("Refusing to overwrite an existing evaluation")
    audit["generation_protocol"] = {"max_new_tokens": 20, "do_sample": False, "batch_size": 1,
                                    "shots": 0, "parser_version": PARSER_VERSION,
                                    "system_prompt": system, "input_truncation": False,
                                    "tokenization": "shared format_prompt + tokenizer default special tokens"}
    rows = []
    save("evaluating")
    with journal.open("x") as handle:
        for index, record in enumerate(records):
            text, gold = shared.extract_text_and_label(record)
            if gold not in TASK_LABELS[args.task]:
                raise ValueError("Unexpected test label")
            prompt = shared.format_prompt(tokenizer, system, text, "llama4scout")
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {key: value.to(model.get_input_embeddings().weight.device) for key, value in inputs.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False,
                                         pad_token_id=tokenizer.pad_token_id)
            generated = outputs[0, inputs["input_ids"].shape[-1]:].tolist()
            raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
            parsed = parse_prediction(raw, TASK_LABELS[args.task])
            row = {"Index": index, "MESSAGE": text, "TRUE_LABEL": gold, "PRED_RAW": raw,
                   "PREDICTION": parsed.label, "PREDICTION_STATUS": parsed.status,
                   "PARSER_VERSION": PARSER_VERSION, "IS_CORRECT": int(parsed.label == gold),
                   "IS_DRY_RUN": 0, "REGIME": "finetuned", "GENERATED_TOKENS": len(generated)}
            handle.write(json.dumps({"row": row, "prompt": prompt, "generated_ids": generated}, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == 309:
                audit["rows_completed"] = len(rows)
                save()
                print(f"EVALUATION {args.task} {len(rows)}/309", flush=True)
    with output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit.update(rows_completed=len(rows), csv_sha256=digest(output), raw_journal_sha256=digest(journal),
                 metrics=score_predictions([row["TRUE_LABEL"] for row in rows],
                                           [row["PREDICTION"] for row in rows], TASK_LABELS[args.task]))
    audit["memory_gib"]["evaluation_complete"] = cuda_memory_snapshot()
    save("completed")
    output.with_suffix(".csv.metadata.json").write_text(json.dumps(audit, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "verify-smoke", "train", "evaluate"], required=True)
    parser.add_argument("--task", choices=["emotion", "polarity"], default="emotion")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--data_manifest", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--reference_smoke_dir", type=Path)
    parser.add_argument("--fp16_initial_scale", type=float)
    args = parser.parse_args()
    full_run = args.stage in ("train", "evaluate")
    if full_run and args.reference_smoke_dir is None:
        parser.error("Full training/evaluation requires --reference_smoke_dir")
    expected_steps = PROTOCOL["expected_full_optimizer_steps"] if full_run else 2
    expected_epochs = PROTOCOL["num_train_epochs_full_run"] if full_run else 1
    args.run_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.run_dir / f"{args.stage}_audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    audit = {
        "status": "preparing", "stage": args.stage, "task": args.task,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "protocol": PROTOCOL,
        "datasets": inventory(args.data_dir, args.data_manifest),
        "source_sha256": {path.name: digest(path) for path in Path(__file__).parent.glob("*.py")},
        "not_a_test_evaluation": args.stage != "evaluate",
        "full_run": full_run,
    }
    if full_run:
        audit["validated_smoke"] = validate_smoke_gate(args.reference_smoke_dir, audit["datasets"])

    def save(status=None):
        if status:
            audit["status"] = status
        audit["updated_at"] = datetime.now(timezone.utc).isoformat()
        temporary = audit_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(audit, indent=2) + "\n")
        temporary.replace(audit_path)

    save()
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import TrainerCallback, set_seed

        set_seed(42)
        loader = load_script("07_llama4_scout_smoke.py")
        model, processor, metadata = loader.load_scout_model(
            runtime_model_dir=str(args.run_dir / "runtime_models"),
            local_files_only=True, expected_gpus=4, device_map=training_device_map(),
        )
        if Path(metadata["compatibility"]["snapshot_path"]).name != REVISION:
            raise RuntimeError("Scout checkpoint differs from the audited prompting run")
        audit["model_loading"] = metadata
        audit["memory_gib"] = {"after_loading": cuda_memory_snapshot()}
        save("model_loaded")
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model.config.use_cache = False
        model.config.text_config.use_cache = False
        audit["memory_gib"]["after_kbit_preparation"] = cuda_memory_snapshot()
        checkpoint = args.run_dir / "adapter"
        if args.stage in ("verify-smoke", "evaluate"):
            training_path = args.run_dir / ("train_audit.json" if full_run else "smoke_audit.json")
            training = json.loads(training_path.read_text())
            if (training["status"] != "completed" or training["datasets"] != audit["datasets"]
                    or training["task"] != args.task or training["protocol"] != PROTOCOL
                    or training["completed_optimizer_steps"] != expected_steps):
                raise RuntimeError("Missing successful training audit or changed datasets")
            audit["training_audit_sha256"] = digest(training_path)
            for filename, checksum in training["adapter_sha256"].items():
                if digest(checkpoint / filename) != checksum:
                    raise RuntimeError("Adapter file changed before reload")
            model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False)
            model.eval()
            tokens = torch.tensor(training["reload_probe_input_ids"], device=model.get_input_embeddings().weight.device)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                actual = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits[:, -1, :].float().cpu()
            expected = torch.load(args.run_dir / "reload_probe.pt", map_location="cpu", weights_only=True)
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
            audit["reload_max_absolute_error"] = (actual - expected).abs().max().item()
            if full_run:
                del actual, expected, tokens
                evaluate_adapter(model, tokenizer, args, audit, save)
                return
            save("completed")
            print("SCOUT_SMOKE_SAVE_RELOAD_PASSED", flush=True)
            return

        targets = [name for name, module in model.named_modules() if re.fullmatch(LORA_TARGETS, name)]
        expert_targets = [name for name in targets if ".experts.linears." in name]
        if len(expert_targets) != metadata["quantized_expert_projections"] or len(targets) <= len(expert_targets):
            raise RuntimeError("Language LoRA targets do not cover all expert projections and attention")
        audit["lora_target_names"] = targets
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                            task_type=TaskType.CAUSAL_LM, target_modules=LORA_TARGETS)
        model = get_peft_model(model, config)
        trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
        if not trainable or any("lora_" not in name or parameter.dtype != torch.float32 for name, parameter in trainable.items()):
            raise RuntimeError("Expected only FP32 LoRA parameters to be trainable")
        audit["trainable_parameters"] = sum(parameter.numel() for parameter in trainable.values())
        audit["memory_gib"]["after_adapters"] = cuda_memory_snapshot()
        datasets = {}
        for split in ("train", "val"):
            records = [json.loads(line) for line in (args.data_dir / f"{split}_{args.task}.jsonl").read_text().splitlines() if line.strip()]
            encoded, lengths = encode_records(tokenizer, records)
            audit[f"{split}_tokenization"] = {
                "rows": len(encoded), "max_tokens": max(lengths),
                "truncated_rows": sum(length > 512 for length in lengths),
                "token_ids_sha256": hashlib.sha256(json.dumps(encoded).encode()).hexdigest(),
                "selection": "all rows in original order" if full_run else "longest serialized training/validation examples",
            }
            selected = select_training_examples(encoded, split, full_run)
            audit[f"{split}_selected_indices"] = [index for index, row in selected]
            datasets[split] = Dataset.from_list([row for index, row in selected])

        config = make_training_config(args.run_dir / "checkpoints", tokenizer.eos_token, full_run=full_run)

        class AuditCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                if any(parameter.dtype != torch.float32 for parameter in trainable.values()):
                    raise RuntimeError("Trainable adapter precision changed after trainer initialization")
                if not model.is_gradient_checkpointing:
                    raise RuntimeError("Gradient checkpointing must be active before Scout training")
                effective = state.train_batch_size * args.gradient_accumulation_steps * args.world_size
                audit["runtime"] = {
                    "effective_batch_size": effective, "train_batch_size": state.train_batch_size,
                    "world_size": args.world_size, "trainer_n_gpu": args.n_gpu,
                    "visible_gpus": torch.cuda.device_count(), "is_model_parallel": trainer.is_model_parallel,
                    "planned_steps": state.max_steps,
                    "gradient_checkpointing": model.is_gradient_checkpointing,
                    "gradient_checkpointing_kwargs": args.gradient_checkpointing_kwargs,
                }
                audit["memory_gib"]["train_begin"] = cuda_memory_snapshot()
                save("checking_batch")
                if effective != 8 or state.train_batch_size != 1 or args.world_size != 1 or not trainer.is_model_parallel or state.max_steps != expected_steps:
                    raise RuntimeError(f"Unexpected batch/topology: {audit['runtime']}")
                save("training")

            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                named_gradients = [(name, parameter.grad) for name, parameter in trainable.items() if parameter.grad is not None]
                gradients = [gradient for name, gradient in named_gradients]
                if any(gradient.dtype != torch.float32 for gradient in gradients):
                    raise RuntimeError("Expected FP32 adapter gradients")
                invalid = [name for name, gradient in named_gradients if not torch.isfinite(gradient).all().item()]
                if not gradients or invalid:
                    audit["gradient_failure"] = {
                        "attempted_update": state.global_step + 1,
                        "loss_scale": trainer.accelerator.scaler.get_scale(),
                        "gradient_tensors": len(gradients), "nonfinite_tensors": len(invalid),
                        "first_nonfinite_names": invalid[:20],
                        "inspection_point": "after Trainer unscale and clipping, before optimizer step",
                    }
                    save()
                    raise RuntimeError("Non-finite gradients" if invalid else "Missing gradients")
                if not any(torch.count_nonzero(gradient).item() for gradient in gradients):
                    raise RuntimeError("All gradients are zero")

            def on_step_end(self, args, state, control, **kwargs):
                if trainer.accelerator.optimizer_step_was_skipped:
                    raise RuntimeError("FP16 overflow skipped an optimizer update")
                audit["completed_optimizer_steps"] = state.global_step
                audit["current_loss_scale"] = trainer.accelerator.scaler.get_scale()
                audit["peak_allocated_gib"] = [torch.cuda.max_memory_allocated(index) / 1024**3 for index in range(4)]
                audit["memory_gib"][f"step_{state.global_step}"] = cuda_memory_snapshot()
                save()

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and any(not math.isfinite(value) for value in logs.values() if isinstance(value, float)):
                    raise RuntimeError("Non-finite training log")

        trainer, audit["adapter_precision_check"] = build_scout_trainer(
            model, args=config, train_dataset=datasets["train"], eval_dataset=datasets["val"],
            processing_class=tokenizer, callbacks=[AuditCallback()],
        )
        audit["loss_configuration"] = configure_scout_loss(trainer)
        if args.fp16_initial_scale is not None:
            audit["loss_scaling"] = configure_scout_loss_scaling(trainer, args.fp16_initial_scale)
        audit["memory_gib"]["after_trainer"] = cuda_memory_snapshot()
        model.eval()
        tokens = torch.tensor([datasets["train"][0]["input_ids"]], device=model.get_input_embeddings().weight.device)
        batch = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), "labels": tokens.clone()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            loss, outputs = trainer.compute_loss(model, batch, return_outputs=True,
                num_items_in_batch=torch.tensor((tokens.numel() - 1) * 8, device=tokens.device))
            direct = torch.nn.functional.cross_entropy(outputs.logits[:, :-1].float().reshape(-1, outputs.logits.shape[-1]),
                tokens[:, 1:].reshape(-1).to(outputs.logits.device))
            torch.testing.assert_close(loss, direct, atol=1e-4, rtol=1e-4)
        audit["loss_normalization_check"] = {
            "direct_nll": direct.item(), "compute_loss_nll": loss.item(),
            "backward_scaling": "Trainer.training_step divides by current_gradient_accumulation_steps",
        }
        del batch, outputs, loss, direct, tokens
        save("ready_to_train")
        trainer.train()
        if trainer.state.global_step != expected_steps or not math.isclose(trainer.state.epoch, expected_epochs):
            raise RuntimeError("Incomplete training budget")
        changed_groups = {}
        for group in ("self_attn", "experts.linears", "shared_expert"):
            changed_groups[group] = sum(torch.count_nonzero(parameter).item() for name, parameter in trainable.items()
                                        if group in name and "lora_B" in name)
        if not all(changed_groups.values()):
            raise RuntimeError(f"Missing adapter updates: {changed_groups}")
        audit["updated_lora_B_nonzero_by_group"] = changed_groups
        trainer.save_model(str(checkpoint))
        tokenizer.save_pretrained(checkpoint)
        audit["adapter_sha256"] = {path.name: digest(path) for path in checkpoint.iterdir() if path.is_file()}
        audit["log_history"] = trainer.state.log_history
        model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
        model.eval()
        tokens = torch.tensor([datasets["val"][0]["input_ids"][:64]], device=model.get_input_embeddings().weight.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits[:, -1, :].float().cpu()
        torch.save(logits, args.run_dir / "reload_probe.pt")
        audit["reload_probe_input_ids"] = tokens.tolist()
        save("completed")
        print("SCOUT_FULL_TRAINING_PASSED" if full_run else "SCOUT_SMOKE_TRAINING_PASSED", flush=True)
    except Exception as error:
        audit["error"] = f"{type(error).__name__}: {error}"
        try:
            audit.setdefault("memory_gib", {})["failure"] = cuda_memory_snapshot()
        except Exception as memory_error:
            audit["memory_diagnostic_error"] = str(memory_error)
        save("failed")
        raise


if __name__ == "__main__":
    main()
