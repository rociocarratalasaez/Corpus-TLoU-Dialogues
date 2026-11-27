"""Controlled GPT-OSS LoRA training and fresh-process held-out evaluation."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path

import gpt_oss_runtime as runtime
from gpt_oss_lora import split_experts
from prediction_scoring import PARSER_VERSION, TASK_LABELS, parse_prediction, score_predictions

spec = importlib.util.spec_from_file_location("evaluation_utils", Path(__file__).with_name("09_gpt_oss_evaluation.py"))
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)

PROTOCOL = dict(num_train_epochs=3, learning_rate=2e-4, effective_batch_size=8,
                per_device_train_batch_size=1, gradient_accumulation_steps=8,
                lora_r=16, lora_alpha=32, lora_dropout=0.05, max_length=512,
                packing=False, seed=42, data_seed=42, weight_decay=0.0,
                warmup_steps=0, lr_scheduler_type="linear", optim="adamw_torch",
                loss="full serialized conversation NLL plus TRL MoE auxiliary loss (0.001)", checkpoint_selection="final epoch",
                base_precision="MXFP4 dequantized to FP16", adapter_precision="FP32",
                lora_targets="q/k/v/o attention and every expert gate_up/down projection",
                topology="one process, model parallelism; no data parallelism",
                gradient_checkpointing=False,
                attention_implementation="eager", router_aux_loss_coef=0.001,
                reasoning_effort="low", expected_optimizer_steps=546)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "train", "evaluate", "verify-smoke"], required=True)
    parser.add_argument("--task", choices=["emotion", "polarity"], required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--data_manifest", type=Path, required=True)
    parser.add_argument("--run_dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.run_dir / f"{args.stage}_audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    shared = utils.shared_evaluator()
    audit = {"status": "preparing", "started_at": utils.now(), "task": args.task,
             "stage": args.stage, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
             "protocol": PROTOCOL, "datasets": utils.dataset_inventory(args.data_dir, args.data_manifest, shared),
             "source_sha256": {p.name: utils.digest(p) for p in Path(__file__).parent.glob("*.py")}}
    def save(status=None):
        if status:
            audit["status"] = status
        audit["updated_at"] = utils.now()
        utils.save_json(audit_path, audit)
    save()
    try:
        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import TrainerCallback, set_seed
        set_seed(42)
        model, tokenizer, audit["model_loading"] = runtime.load_model()
        model.set_attn_implementation("eager")
        # The pinned checkpoint caches 0.9 on the model instance. TRL 1.9 only
        # updates config to 0.001, while the native GPT-OSS forward reads this
        # cached instance attribute. Set both so the declared SFT value applies.
        audit["original_router_aux_loss_coef"] = model.router_aux_loss_coef
        model.config.router_aux_loss_coef = PROTOCOL["router_aux_loss_coef"]
        model.router_aux_loss_coef = PROTOCOL["router_aux_loss_coef"]
        audit["expert_equivalence"] = split_experts(model)
        save("model_loaded")
        checkpoint = args.run_dir / "adapter"
        if args.stage in ("evaluate", "verify-smoke"):
            training_stage = "smoke" if args.stage == "verify-smoke" else "train"
            training = json.loads((args.run_dir / f"{training_stage}_audit.json").read_text())
            if training["status"] != "completed":
                raise RuntimeError("Refusing to evaluate an incomplete adapter")
            audit["training_audit_sha256"] = utils.digest(args.run_dir / f"{training_stage}_audit.json")
            model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False)
            model.eval()
            if args.stage == "verify-smoke":
                ids = torch.tensor(training["reload_probe"]["input_ids"], device=model.get_input_embeddings().weight.device)
                with torch.inference_mode():
                    logits = model(input_ids=ids, use_cache=False).logits[:, -1, :].float().cpu()
                expected = torch.load(args.run_dir / "reload_probe.pt", weights_only=True)
                torch.testing.assert_close(logits, expected, atol=2e-3, rtol=2e-3)
                audit["reload_max_absolute_error"] = (logits - expected).abs().max().item()
                save("completed")
                print("SMOKE_SAVE_RELOAD_PASSED", flush=True)
                return
            rows = []
            output = args.run_dir / f"gptoss20b_finetuned_{args.task}.csv"
            journal = output.with_suffix(".raw.jsonl")
            system = shared.EMOTION_SYSTEM if args.task == "emotion" else shared.POLARITY_SYSTEM
            save("evaluating")
            with journal.open("x") as handle:
                for index, record in enumerate(shared.load_records(str(args.data_dir), "test", args.task)):
                    text, gold = shared.extract_text_and_label(record)
                    result = runtime.generate(model, tokenizer, utils.messages_for(system, text))
                    parsed = parse_prediction(result["final"], TASK_LABELS[args.task])
                    row = dict(Index=index, MESSAGE=text, TRUE_LABEL=gold, PRED_RAW=result["final"],
                               PREDICTION=parsed.label, PREDICTION_STATUS=parsed.status, PARSER_VERSION=PARSER_VERSION,
                               IS_CORRECT=int(parsed.label == gold), IS_DRY_RUN=0, FINAL_STATUS=result["final_status"],
                               GENERATED_TOKENS=result["generated_tokens"], HIT_TOKEN_LIMIT=int(result["hit_token_limit"]))
                    handle.write(json.dumps({"row": row, "generation": result}, ensure_ascii=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    rows.append(row)
                    if (index + 1) % 10 == 0:
                        audit["rows_completed"] = len(rows)
                        save()
                        print(f"EVALUATION {len(rows)}/309", flush=True)
            with output.open("x", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            if len(rows) != 309:
                raise RuntimeError("Incomplete test evaluation")
            audit.update(rows_completed=len(rows), csv_sha256=utils.digest(output),
                         raw_journal_sha256=utils.digest(journal),
                         metrics=score_predictions([r["TRUE_LABEL"] for r in rows], [r["PREDICTION"] for r in rows], TASK_LABELS[args.task]),
                         generation_protocol={"max_new_tokens": 2048, "reasoning_effort": "low", "do_sample": False,
                                              "scored_channel": "complete final only", "parser_version": PARSER_VERSION})
            save("completed")
            utils.save_json(output.with_suffix(".csv.metadata.json"), audit)
            return

        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
        smoke = args.stage == "smoke"
        datasets = {}
        for split in ("train", "val"):
            records = shared.load_records(str(args.data_dir), split, args.task)
            encoded = []
            lengths = []
            for record in records:
                rendered = tokenizer.apply_chat_template(record["messages"], tokenize=False,
                             add_generation_prompt=False, reasoning_effort="low")
                if "Reasoning: low" not in rendered or "<|channel|>final<|message|>" not in rendered:
                    raise ValueError("Supervised native final-channel formatting missing")
                ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
                lengths.append(len(ids))
                encoded.append({"input_ids": ids[:512], "attention_mask": [1] * min(len(ids), 512)})
            audit[f"{split}_tokenization"] = {"rows": len(encoded), "max_tokens": max(lengths),
                "truncated_rows": sum(n > 512 for n in lengths),
                "token_ids_sha256": __import__("hashlib").sha256(json.dumps(encoded).encode()).hexdigest()}
            if smoke:
                # Longest examples exercise the real memory bound. No test data.
                encoded = sorted(encoded, key=lambda row: len(row["input_ids"]), reverse=True)[:16 if split == "train" else 2]
            datasets[split] = Dataset.from_list(encoded)
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"])
        model = get_peft_model(model, config)
        trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
        if not trainable or any("lora_" not in name or param.dtype != torch.float32 for name, param in trainable.items()):
            raise RuntimeError("Expected only FP32 LoRA parameters to be trainable")
        audit["trainable_parameters"] = sum(p.numel() for p in trainable.values())
        audit["trainable_parameter_names"] = list(trainable)
        model.config.use_cache = False
        expected_steps = 2 if smoke else 546
        sft = SFTConfig(output_dir=str(args.run_dir / "checkpoints"), num_train_epochs=1 if smoke else 3,
                        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
                        learning_rate=2e-4, weight_decay=0, warmup_steps=0, lr_scheduler_type="linear",
                        optim="adamw_torch", seed=42, data_seed=42, fp16=True, bf16=False,
                        # Keep activations: recomputing dynamically routed experts
                        # across devices can restore dropout RNG on the wrong GPU.
                        gradient_checkpointing=False,
                        max_length=512, packing=False, completion_only_loss=False, assistant_only_loss=False,
                        loss_type="nll", router_aux_loss_coef=0.001,
                        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
                        load_best_model_at_end=False, logging_steps=1 if smoke else 10,
                        report_to="none", dataloader_num_workers=0, max_grad_norm=1.0,
                        eos_token=tokenizer.eos_token, dataset_kwargs={"skip_prepare_dataset": True})

        class AuditCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                effective = state.train_batch_size * args.gradient_accumulation_steps * args.world_size
                audit["runtime"] = {"effective_batch_size": effective, "train_batch_size": state.train_batch_size,
                    "world_size": args.world_size, "trainer_n_gpu": args.n_gpu, "visible_gpus": torch.cuda.device_count(),
                    "is_model_parallel": trainer.is_model_parallel, "planned_steps": state.max_steps}
                save("checking_batch")
                if effective != 8 or state.train_batch_size != 1 or args.world_size != 1 or not trainer.is_model_parallel or state.max_steps != expected_steps:
                    raise RuntimeError(f"Unexpected batch/topology/update budget: {audit['runtime']}")
                save("training")
                print("BATCH_AUDIT " + json.dumps(audit["runtime"]), flush=True)

            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                grads = [p.grad for p in trainable.values() if p.grad is not None]
                if not grads or any(not torch.isfinite(g).all().item() for g in grads):
                    raise RuntimeError("Missing or non-finite adapter gradients")
                if not any(torch.count_nonzero(g).item() for g in grads):
                    raise RuntimeError("All adapter gradients are zero")

            def on_step_end(self, args, state, control, **kwargs):
                if trainer.accelerator.optimizer_step_was_skipped:
                    raise RuntimeError("FP16 overflow skipped an optimizer update")
                audit.update(completed_optimizer_steps=state.global_step, completed_epoch=state.epoch)
                save()

            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs and any(not math.isfinite(v) for v in logs.values() if isinstance(v, float)):
                    raise RuntimeError(f"Non-finite training log: {logs}")

        trainer = SFTTrainer(model=model, args=sft, train_dataset=datasets["train"], eval_dataset=datasets["val"],
                             processing_class=tokenizer, callbacks=[AuditCallback()])
        if smoke:
            model.eval()
            ids = torch.tensor([datasets["train"][0]["input_ids"]], device=model.get_input_embeddings().weight.device)
            probe = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                loss, outputs = trainer.compute_loss(model, probe, return_outputs=True,
                    num_items_in_batch=torch.tensor((ids.numel() - 1) * 8, device=ids.device))
                direct_nll = torch.nn.functional.cross_entropy(outputs.logits[:, :-1].float().reshape(-1, outputs.logits.shape[-1]),
                    ids[:, 1:].reshape(-1).to(outputs.logits.device))
                normalized_nll = loss - sft.router_aux_loss_coef * outputs.aux_loss.to(loss.device)
                torch.testing.assert_close(normalized_nll * 8, direct_nll, atol=1e-4, rtol=1e-4)
            audit["loss_normalization_check"] = {"direct_nll": direct_nll.item(),
                "accumulation_normalized_nll": normalized_nll.item(), "gradient_accumulation_steps": 8}
            del outputs, loss, direct_nll, normalized_nll, probe, ids
            save()
        trainer.train()
        if trainer.state.global_step != expected_steps or not math.isclose(trainer.state.epoch, 1 if smoke else 3):
            raise RuntimeError("Incomplete training budget")
        if not any(torch.count_nonzero(p).item() for n, p in trainable.items() if "lora_B" in n):
            raise RuntimeError("LoRA B matrices did not change from initialization")
        trainer.save_model(str(checkpoint))
        tokenizer.save_pretrained(checkpoint)
        trainer.save_state()
        audit["log_history"] = trainer.state.log_history
        audit["adapter_sha256"] = {p.name: utils.digest(p) for p in checkpoint.iterdir() if p.is_file()}
        audit["peak_allocated_gib"] = [torch.cuda.max_memory_allocated(i) / 1024**3 for i in range(torch.cuda.device_count())]
        if smoke:
            # Remove Accelerate's training autocast wrapper: compare against the
            # exact FP16-base/FP32-adapter inference path used after fresh reload.
            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            model.eval()
            model.gradient_checkpointing_disable()
            ids = torch.tensor([datasets["val"][0]["input_ids"][:64]], device=model.get_input_embeddings().weight.device)
            with torch.inference_mode():
                logits = model(input_ids=ids, use_cache=False).logits[:, -1, :].float().cpu()
            torch.save(logits, args.run_dir / "reload_probe.pt")
            audit["reload_probe"] = {"input_ids": ids.tolist()}
        save("completed")
        print(f"TRAINING_COMPLETED {args.task} steps={expected_steps}", flush=True)
    except Exception as error:
        audit["error"] = f"{type(error).__name__}: {error}"
        save("failed")
        raise


if __name__ == "__main__":
    main()
