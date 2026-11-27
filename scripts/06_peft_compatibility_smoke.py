#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path


MODEL_CONFIGS = {
    "gemma4moe": {
        "model_id": "google/gemma-4-26B-A4B-it",
        "target_modules": (
            r"^model\.language_model\..*\."
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        ),
    },
    "qwen35": {
        "model_id": "Qwen/Qwen3.5-9B",
        "target_modules": (
            r"^model\.language_model\..*\."
            r"(q_proj|k_proj|v_proj|o_proj|out_proj|in_proj_qkv|in_proj_z|"
            r"in_proj_b|in_proj_a|gate_proj|up_proj|down_proj)$"
        ),
    },
    "ministral3": {
        "model_id": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "target_modules": (
            r"^model\.language_model\..*\."
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        ),
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_family", required=True, choices=MODEL_CONFIGS)
    parser.add_argument("--output_dir", default="results/peft_compatibility")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    config = MODEL_CONFIGS[args.model_family]
    model_id = config["model_id"]
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer_kwargs = {
        "token": False,
        "trust_remote_code": True,
    }
    if args.model_family == "ministral3":
        tokenizer_kwargs["fix_mistral_regex"] = True
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = "auto"
    max_memory = None
    if args.model_family == "gemma4moe" and torch.cuda.device_count() > 1:
        device_map = "balanced"
        max_memory = {
            gpu_index: "27GiB" for gpu_index in range(torch.cuda.device_count())
        }

    load_kwargs = {
        "token": False,
        "trust_remote_code": True,
        "device_map": device_map,
        "max_memory": max_memory,
        "dtype": compute_dtype,
    }
    if args.model_family != "gemma4moe":
        load_kwargs["quantization_config"] = quantization_config
    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    parameter_summary = {}
    for parameter in model.parameters():
        summary_key = (
            parameter.__class__.__name__,
            str(parameter.dtype),
            str(parameter.device),
        )
        parameter_summary[summary_key] = parameter_summary.get(summary_key, 0) + (
            parameter.numel() * parameter.element_size()
        )
    for summary_key, parameter_bytes in sorted(parameter_summary.items()):
        print(
            "PARAMETER_MEMORY",
            *summary_key,
            f"{parameter_bytes / (1024 ** 3):.3f} GiB",
            flush=True,
        )
    if args.model_family == "gemma4moe":
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=config["target_modules"],
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        ),
    )

    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    invalid_trainable = [
        name
        for name in trainable_names
        if "language_model" not in name or any(token in name.lower() for token in ("vision", "visual", "projector"))
    ]
    if not trainable_names:
        raise RuntimeError("No trainable LoRA parameters were created")
    if invalid_trainable:
        raise RuntimeError(f"Non-language parameters are trainable: {invalid_trainable[:10]}")

    messages = [
        {"role": "system", "content": "Classify the polarity as Positive, Negative, or Neutral."},
        {"role": "user", "content": "I look good."},
        {"role": "assistant", "content": "Positive"},
    ]
    template_kwargs = {"tokenize": False, "add_generation_prompt": False}
    if args.model_family == "qwen35":
        template_kwargs["enable_thinking"] = False
    text = tokenizer.apply_chat_template(messages, **template_kwargs)
    batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    input_device = model.get_input_embeddings().weight.device
    batch = {key: value.to(input_device) for key, value in batch.items()}
    labels = batch["input_ids"].clone()
    output = model(**batch, labels=labels)
    output.loss.backward()

    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    result = {
        "status": "ok",
        "model_family": args.model_family,
        "model_id": model_id,
        "loss": float(output.loss.detach().cpu()),
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "trainable_percent": 100 * trainable_parameters / total_parameters,
        "trainable_module_count": len(trainable_names),
        "vision_parameters_trainable": False,
        "quantization": "bf16" if args.model_family == "gemma4moe" else "4bit-nf4-double-quant",
        "compute_dtype": str(compute_dtype),
        "max_cuda_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.model_family}_peft_smoke.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
