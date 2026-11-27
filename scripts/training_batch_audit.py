"""Fail-fast batch accounting for controlled single-GPU reruns."""

import hashlib
import importlib.metadata
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path


class BatchAudit:
    def __init__(self, checkpoint_dir, data_dir, task, model_id, seed, expected_batch, expected_steps):
        self.path = Path(checkpoint_dir) / "batch_audit.json"
        self.expected_batch = expected_batch
        self.expected_steps = expected_steps
        self.report = {
            "model_id": model_id, "task": task, "seed": seed,
            "expected_effective_batch_size": expected_batch,
            "expected_optimizer_steps": expected_steps,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "datasets": {
                split: hashlib.sha256((Path(data_dir) / f"{split}_{task}.jsonl").read_bytes()).hexdigest()
                for split in ("train", "val", "test")
            },
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes")
            },
        }

    def save(self, status):
        self.report.update(status=status, updated_at_utc=datetime.now(timezone.utc).isoformat())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.report, indent=2) + "\n", encoding="utf-8")

    def begin(self, args, state, trainer, torch, model):
        actual_batch = state.train_batch_size * args.gradient_accumulation_steps * args.world_size
        computed_steps = math.ceil(math.ceil(len(trainer.train_dataset) / state.train_batch_size) / args.gradient_accumulation_steps) * args.num_train_epochs
        self.report.update(
            visible_gpu_count=torch.cuda.device_count(),
            gpu_name=torch.cuda.get_device_name(0),
            trainer_n_gpu=args.n_gpu, world_size=args.world_size,
            per_device_train_batch_size=args.per_device_train_batch_size,
            train_batch_size=state.train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            effective_batch_size=actual_batch,
            train_rows=len(trainer.train_dataset), val_rows=len(trainer.eval_dataset),
            planned_optimizer_steps=state.max_steps, computed_optimizer_steps=computed_steps,
            num_train_epochs=args.num_train_epochs,
            bf16=args.bf16, fp16=args.fp16,
            learning_rate=args.learning_rate,
            model_revision=getattr(model.config, "_commit_hash", None),
            device_map={key: str(value) for key, value in getattr(model, "hf_device_map", {}).items()},
        )
        self.save("checking")
        if torch.cuda.device_count() != 1 or args.n_gpu != 1 or args.world_size != 1:
            self.save("rejected_topology")
            raise RuntimeError("Unexpected multi-GPU/process topology; refusing to train")
        if actual_batch != self.expected_batch or state.train_batch_size != args.per_device_train_batch_size:
            self.save("rejected_batch")
            raise RuntimeError(f"Effective batch {actual_batch} does not match {self.expected_batch}")
        if state.max_steps != computed_steps or (self.expected_steps is not None and state.max_steps != self.expected_steps):
            self.save("rejected_steps")
            raise RuntimeError(f"Unexpected optimizer budget: {state.max_steps}; computed={computed_steps}; expected={self.expected_steps}")
        self.save("training")
        print("BATCH_AUDIT " + json.dumps(self.report), flush=True)

    def end(self, args, state, torch):
        self.report.update(
            completed_optimizer_steps=state.global_step, completed_epoch=state.epoch,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
        )
        if state.global_step != self.report["planned_optimizer_steps"] or not math.isclose(state.epoch, args.num_train_epochs, abs_tol=1e-6):
            self.save("incomplete")
            raise RuntimeError("Training stopped before the declared epoch/update budget")
        self.save("completed")
        print("BATCH_AUDIT " + json.dumps(self.report), flush=True)
