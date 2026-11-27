#!/usr/bin/env python3
"""Minimal text-only inference smoke test for quantized Llama 4 Scout."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path


DEFAULT_MODEL_ID = "meta-llama/Llama-4-Scout-17B-16E-Instruct"


def prepare_compatible_snapshot(model_id, runtime_root, local_files_only=False):
    from huggingface_hub import snapshot_download

    snapshot_path = Path(
        snapshot_download(
            repo_id=model_id,
            cache_dir=os.environ.get("HF_HUB_CACHE"),
            local_files_only=local_files_only,
        )
    )
    config_path = snapshot_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = config.get("text_config", {})
    original_value = text_config.get("attn_temperature_tuning")
    patched_value = original_value
    if isinstance(original_value, int) and not isinstance(original_value, bool):
        patched_value = bool(original_value)
        text_config["attn_temperature_tuning"] = patched_value

    runtime_path = Path(runtime_root) / model_id.replace("/", "--") / snapshot_path.name
    runtime_path.mkdir(parents=True, exist_ok=True)
    for source in snapshot_path.iterdir():
        if source.name == "config.json":
            continue
        destination = runtime_path / source.name
        if destination.exists() or destination.is_symlink():
            continue
        destination.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    (runtime_path / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return runtime_path, {
        "snapshot_path": str(snapshot_path),
        "runtime_path": str(runtime_path),
        "attn_temperature_tuning_original": original_value,
        "attn_temperature_tuning_patched": patched_value,
    }


def load_scout_model(model_id=DEFAULT_MODEL_ID, runtime_model_dir="runtime_models",
                     local_files_only=True, expected_gpus=3, device_map=None):
    import bitsandbytes
    import huggingface_hub
    import torch
    import transformers
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )
    from llama4_quantized_experts import install_quantizable_experts

    install_quantizable_experts()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    cuda_device_count = torch.cuda.device_count()
    if cuda_device_count != expected_gpus:
        raise RuntimeError(f"Expected {expected_gpus} CUDA devices, found {cuda_device_count}")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"torch.cuda.device_count()={cuda_device_count}")
    for index in range(cuda_device_count):
        print(f"cuda:{index}={torch.cuda.get_device_name(index)}")

    model_source, compatibility = prepare_compatible_snapshot(
        model_id,
        runtime_model_dir,
        local_files_only,
    )
    for index in range(cuda_device_count):
        torch.cuda.reset_peak_memory_stats(index)

    max_memory = {index: "26GiB" for index in range(cuda_device_count)}
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(
        str(model_source),
        local_files_only=True,
    )
    model, loading_info = AutoModelForImageTextToText.from_pretrained(
        str(model_source),
        dtype=torch.float16,
        local_files_only=True,
        device_map="balanced" if device_map is None else device_map,
        max_memory=max_memory,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        quantization_config=quantization_config,
        output_loading_info=True,
    )
    loading_errors = {key: value for key, value in loading_info.items() if value}
    if loading_errors:
        raise RuntimeError(f"Checkpoint loading was not exact: {loading_errors}")
    expert_modules = [
        module for name, module in model.named_modules()
        if ".experts.linears." in name and name.endswith(("gate_up_proj", "down_proj"))
    ]
    text_config = model.config.text_config
    expected_expert_modules = (
        text_config.num_hidden_layers // text_config.interleave_moe_layer_step
        * text_config.num_local_experts * 2
    )
    if len(expert_modules) != expected_expert_modules or not all(
        isinstance(module, bitsandbytes.nn.Linear4bit) and module.weight.quant_state is not None
        for module in expert_modules
    ):
        raise RuntimeError("Not every routed expert projection was quantized to NF4")
    if any(str(device) in {"cpu", "disk"} for device in model.hf_device_map.values()):
        raise RuntimeError("Unexpected CPU/disk offload")
    model.eval()
    print(f"Loaded {len(expert_modules)} NF4 expert projections", flush=True)
    print(f"Device map: {model.hf_device_map}", flush=True)
    metadata = {
        "model_id": model_id,
        "quantization": "on-the-fly-nf4",
        "loader": "transformers-direct",
        "expert_layout": "split-linear-nf4",
        "quantized_expert_projections": len(expert_modules),
        "cuda_devices": cuda_device_count,
        "device_map": getattr(model, "hf_device_map", {}),
        "compatibility": compatibility,
        "libraries": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "bitsandbytes": bitsandbytes.__version__,
            "accelerate": importlib.metadata.version("accelerate"),
        },
    }
    return model, processor, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", default="results/peft_compatibility/llama4_scout_inference_smoke.json")
    parser.add_argument("--runtime_model_dir", default="runtime_models")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--expected_gpus", type=int, default=3)
    args = parser.parse_args()

    import torch

    model, processor, metadata = load_scout_model(
        args.model_id, args.runtime_model_dir, args.local_files_only, args.expected_gpus
    )
    cuda_device_count = metadata["cuda_devices"]

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Respond with exactly the word OK."}],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(input_device) for key, value in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
        )
    generated_ids = output_ids[0, inputs["input_ids"].shape[-1]:]
    response = processor.decode(generated_ids, skip_special_tokens=True).strip()
    if response != "OK":
        raise RuntimeError(f"Smoke response did not match 'OK': {response!r}")

    cuda_memory_gib = {
        str(index): {
            "device_name": torch.cuda.get_device_name(index),
            "max_allocated_gib": torch.cuda.max_memory_allocated(index) / (1024 ** 3),
            "max_reserved_gib": torch.cuda.max_memory_reserved(index) / (1024 ** 3),
        }
        for index in range(cuda_device_count)
    }

    result = {
        **metadata,
        "status": "ok",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "response": response,
        "cuda_devices": cuda_device_count,
        "max_cuda_memory_gib": max(
            values["max_allocated_gib"] for values in cuda_memory_gib.values()
        ),
        "cuda_memory_gib": cuda_memory_gib,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
