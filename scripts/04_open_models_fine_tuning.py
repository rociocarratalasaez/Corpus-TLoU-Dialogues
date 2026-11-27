#!/usr/bin/env python3
"""
04_open_models_fine_tuning.py

Fine-tuning script (PEFT / LoRA / QLoRA) and evaluation pipeline for Gemma 4,
Llama 3, Qwen 3 and Mistral models on the unified TLoU dataset.
"""

import os
import sys
import json
import argparse

from prediction_scoring import PARSER_VERSION, parse_prediction
import pandas as pd

POLARITY_SYSTEM = "What is the polarity of the following text? Respond with 'Positive', 'Negative' or 'Neutral'."
EMOTION_SYSTEM = "What is the emotion of the following text? Respond with 'Anger', 'Empathy', 'Fear', 'Happy', 'Sad', 'Neutral', 'Surprised'."

POLARITY_CLASSES = ["Positive", "Negative", "Neutral"]
EMOTION_CLASSES = ["Anger", "Empathy", "Fear", "Happy", "Sad", "Neutral", "Surprised"]

DEFAULT_MODELS = {
    "gemma4": "google/gemma-4-12B-it",
    "llama3": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen3-8B",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen35": "Qwen/Qwen3.5-9B",
    "ministral3": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "gemma4moe": "google/gemma-4-26B-A4B-it",
    "gptoss20b": "openai/gpt-oss-20b",
}

MULTIMODAL_TEXT_FAMILIES = {"qwen35", "ministral3", "gemma4moe"}
LANGUAGE_LORA_TARGETS = {
    "gemma4moe": (
        r"^model\.language_model\..*\."
        r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    ),
    "qwen35": (
        r"^model\.language_model\..*\."
        r"(q_proj|k_proj|v_proj|o_proj|out_proj|in_proj_qkv|in_proj_z|"
        r"in_proj_b|in_proj_a|gate_proj|up_proj|down_proj)$"
    ),
    "ministral3": (
        r"^model\.language_model\..*\."
        r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    ),
}

def load_jsonl_dataset(filepath):
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

def apply_chat_template(tokenizer, messages, add_generation_prompt=False, model_family=None):
    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if model_family in {"qwen", "qwen35"}:
        template_kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **template_kwargs)


def format_training_example(tokenizer, item, model_family):
    messages = item["messages"]
    sys_content = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_content = next((m["content"] for m in messages if m["role"] == "user"), "")
    assistant_content = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    
    formatted_messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content}
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        try:
            return apply_chat_template(tokenizer, formatted_messages, model_family=model_family)
        except Exception:
            pass
    return f"<system>\n{sys_content}\n</system>\n<user>\n{user_content}\n</user>\n<assistant>\n{assistant_content}\n"

def train_peft_model(model_family, model_id, task, data_dir, checkpoint_dir, n_epochs=3, batch_size=4, lr=2e-4, lora_r=16, lora_alpha=32, quantization="4bit", seed=42, dry_run=False, local_files_only=False, require_single_gpu=False, expected_optimizer_steps=None):
    print(f"\n==================================================")
    print(f"Fine-Tuning Open-Model (PEFT/LoRA) | Family: {model_family} | Model ID: {model_id} | Task: {task}")
    print(f"==================================================")
    
    if dry_run:
        print("Dry-run mode enabled: Simulating fine-tuning job...")
        os.makedirs(checkpoint_dir, exist_ok=True)
        dummy_adapter = os.path.join(checkpoint_dir, "adapter_config.json")
        with open(dummy_adapter, "w") as f:
            json.dump({"base_model_name_or_path": model_id, "peft_type": "LORA"}, f)
        print(f"Created simulated checkpoint adapter config: {dummy_adapter}")
        return checkpoint_dir
        
    try:
        import torch
        from datasets import Dataset
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, TrainerCallback
        from peft import LoraConfig, TaskType
        from trl import SFTTrainer, SFTConfig
    except ImportError:
        print("Error: PyTorch, Transformers, Datasets, PEFT, and TRL are required for fine-tuning.")
        print("Run: pip install torch transformers datasets peft trl accelerate bitsandbytes")
        sys.exit(1)
        
    if require_single_gpu and (torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1):
        raise RuntimeError("Controlled single-GPU training requires exactly one visible CUDA device and one process")
    if expected_optimizer_steps is not None and not require_single_gpu:
        raise ValueError("--expected_optimizer_steps requires --require_single_gpu")

    train_records = load_jsonl_dataset(os.path.join(data_dir, f"train_{task}.jsonl"))
    val_records = load_jsonl_dataset(os.path.join(data_dir, f"val_{task}.jsonl"))
    
    tokenizer_kwargs = {
        "trust_remote_code": True,
        "local_files_only": local_files_only,
    }
    if model_family == "ministral3":
        tokenizer_kwargs["fix_mistral_regex"] = True
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    train_texts = [format_training_example(tokenizer, item, model_family) for item in train_records]
    val_texts = [format_training_example(tokenizer, item, model_family) for item in val_records]
    
    train_dataset = Dataset.from_dict({"text": train_texts})
    val_dataset = Dataset.from_dict({"text": val_texts})
    
    load_kwargs = {
        "trust_remote_code": True,
        "device_map": {"": 0} if require_single_gpu else "auto",
        "local_files_only": local_files_only,
    }
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if model_family == "gemma4moe":
        load_kwargs.update({
            "device_map": "balanced",
            "dtype": compute_dtype,
            "max_memory": {
                index: "27GiB" for index in range(torch.cuda.device_count())
            },
        })
        print("Gemma 4 MoE uses BF16 LoRA; generic bitsandbytes QLoRA leaves most expert weights unquantized.")
    elif model_family == "gptoss20b":
        from transformers import Mxfp4Config

        if torch.cuda.device_count() < 2:
            raise RuntimeError(
                "gpt-oss-20b requires two V100 GPUs when MXFP4 is dequantized"
            )
        load_kwargs.update({
            "device_map": "balanced",
            "dtype": torch.float16,
            "max_memory": {
                index: "28GiB" for index in range(torch.cuda.device_count())
            },
            "quantization_config": Mxfp4Config(dequantize=True),
        })
        print("GPT-OSS uses FP16 LoRA because V100 does not support MXFP4 kernels.")
    elif quantization == "4bit":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "8bit":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        
    model_loader = AutoModelForImageTextToText if model_family in MULTIMODAL_TEXT_FAMILIES else AutoModelForCausalLM
    model = model_loader.from_pretrained(model_id, **load_kwargs)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=LANGUAGE_LORA_TARGETS.get(model_family, "all-linear"),
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    
    effective_batch_size = batch_size * 2
    per_device_batch_size = 1 if model_family in MULTIMODAL_TEXT_FAMILIES | {"gptoss20b"} else batch_size
    gradient_accumulation_steps = max(1, effective_batch_size // per_device_batch_size)

    sft_config = SFTConfig(
        output_dir=checkpoint_dir,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=lr,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=False,
        fp16=not torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        report_to="none",
        max_length=512,
        packing=False,
        loss_type="nll",
        gradient_checkpointing=model_family in MULTIMODAL_TEXT_FAMILIES | {"gptoss20b"},
        seed=seed,
        data_seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    if require_single_gpu:
        from training_batch_audit import BatchAudit

        audit = BatchAudit(
            checkpoint_dir, data_dir, task, model_id, seed,
            effective_batch_size, expected_optimizer_steps,
        )

        class ControlledBatchCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                audit.begin(args, state, trainer, torch, model)

            def on_train_end(self, args, state, control, **kwargs):
                audit.end(args, state, torch)

        trainer.add_callback(ControlledBatchCallback())

    print("Starting SFT fine-tuning training...")
    trainer.train()
    
    trainer.model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    print(f"Fine-tuned model checkpoint saved to: {checkpoint_dir}")
    return checkpoint_dir

def evaluate_peft_model(model_family, model_id, task, data_dir, output_dir, checkpoint_dir=None, dry_run=False, local_files_only=False):
    print(f"\n==================================================")
    print(f"Evaluating Fine-Tuned Open-Model | Family: {model_family} | Task: {task}")
    print(f"==================================================")
    
    records = load_jsonl_dataset(os.path.join(data_dir, f"test_{task}.jsonl"))
    sys_prompt = POLARITY_SYSTEM if task == "polarity" else EMOTION_SYSTEM
    valid_classes = POLARITY_CLASSES if task == "polarity" else EMOTION_CLASSES
    
    if not dry_run:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        from peft import PeftModel
        
        ckpt_path = checkpoint_dir or os.path.join("checkpoints", f"{model_family}_{task}_lora")
        print(f"Loading base model '{model_id}' and adapter from '{ckpt_path}'...")
        tokenizer_kwargs = {
            "trust_remote_code": True,
            "local_files_only": True,
        }
        if model_family == "ministral3":
            tokenizer_kwargs["fix_mistral_regex"] = True
        tokenizer = AutoTokenizer.from_pretrained(ckpt_path, **tokenizer_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        eval_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        model_loader = AutoModelForImageTextToText if model_family in MULTIMODAL_TEXT_FAMILIES else AutoModelForCausalLM
        eval_load_kwargs = {
            "device_map": "balanced" if model_family in {"gemma4moe", "gptoss20b"} else "auto",
            "dtype": eval_dtype,
            "trust_remote_code": True,
            "local_files_only": local_files_only,
        }
        if model_family in {"gemma4moe", "gptoss20b"}:
            eval_load_kwargs["max_memory"] = {
                index: "27GiB" for index in range(torch.cuda.device_count())
            }
        if model_family == "gptoss20b":
            from transformers import Mxfp4Config

            eval_load_kwargs.update({
                "dtype": torch.float16,
                "quantization_config": Mxfp4Config(dequantize=True),
            })
        base_model = model_loader.from_pretrained(model_id, **eval_load_kwargs)
        model = PeftModel.from_pretrained(base_model, ckpt_path)
        model.eval()
        
    results = []
    print(f"Evaluating {len(records)} test samples...")
    
    for idx, item in enumerate(records):
        messages = item["messages"]
        user_text = next(m["content"] for m in messages if m["role"] == "user")
        true_label = next(m["content"] for m in messages if m["role"] == "assistant")
        
        if dry_run:
            pred_raw = "DRY_RUN"
        else:
            prompt_messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}]
            prompt_text = apply_chat_template(
                tokenizer,
                prompt_messages,
                add_generation_prompt=True,
                model_family=model_family,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt")
            input_device = model.get_input_embeddings().weight.device
            inputs = {key: value.to(input_device) for key, value in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
            pred_raw = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            
        parsed = parse_prediction(pred_raw, valid_classes)
        pred_normalized = parsed.label

        results.append({
            "Index": idx,
            "MESSAGE": user_text,
            "TRUE_LABEL": true_label,
            "PRED_RAW": pred_raw,
            "PREDICTION": pred_normalized,
            "PREDICTION_STATUS": parsed.status,
            "PARSER_VERSION": PARSER_VERSION,
            "IS_CORRECT": 1 if pred_normalized == true_label else 0,
            "IS_DRY_RUN": 1 if dry_run else 0,
        })
        
    df_results = pd.DataFrame(results)
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"{model_family}_finetuned_{task}.csv")
    df_results.to_csv(out_csv, index=False)
    
    print(f"Fine-tuned evaluation complete for {model_family} [{task}]")
    print(f"Results saved to: {out_csv}")
    if dry_run:
        print("Accuracy: not computed for dry-run output")
    else:
        acc = df_results["IS_CORRECT"].mean()
        print(f"Accuracy: {acc * 100:.2f}%")
    return out_csv

def main():
    parser = argparse.ArgumentParser(description="Fine-Tuning & Evaluation for Gemma 4, Llama 3, Qwen and Mistral")
    parser.add_argument("--mode", type=str, default="train_and_eval", choices=["train", "evaluate", "train_and_eval"])
    parser.add_argument("--model_family", type=str, default="gemma4", choices=["gemma4", "llama3", "qwen", "mistral", "qwen35", "ministral3", "gemma4moe", "custom"])
    parser.add_argument("--model_id", type=str, default=None, help="Base Hugging Face Model ID")
    parser.add_argument("--task", type=str, default="both", choices=["polarity", "emotion", "both"])
    parser.add_argument("--data_dir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "open_models_finetuned"))
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--n_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "8bit", "none"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--require_single_gpu", action="store_true")
    parser.add_argument("--expected_optimizer_steps", type=int, default=None)
    
    args = parser.parse_args()
    if args.expected_optimizer_steps is not None and (not args.require_single_gpu or args.expected_optimizer_steps < 1):
        parser.error("--expected_optimizer_steps must be positive and requires --require_single_gpu")
    
    if args.model_family == "custom" and not args.model_id:
        parser.error("--model_id is required when --model_family custom is used")
    model_id = args.model_id or DEFAULT_MODELS[args.model_family]
    tasks_to_run = ["polarity", "emotion"] if args.task == "both" else [args.task]
    
    for t in tasks_to_run:
        ckpt_dir = args.checkpoint_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "checkpoints", f"{args.model_family}_{t}_lora")
        if args.mode in ["train", "train_and_eval"]:
            train_peft_model(args.model_family, model_id, t, args.data_dir, ckpt_dir, args.n_epochs, args.batch_size, args.lr, args.lora_r, args.lora_alpha, args.quantization, args.seed, args.dry_run, args.local_files_only, args.require_single_gpu, args.expected_optimizer_steps)
        if args.mode in ["evaluate", "train_and_eval"]:
            evaluate_peft_model(args.model_family, model_id, t, args.data_dir, args.output_dir, ckpt_dir, args.dry_run, args.local_files_only)

if __name__ == "__main__":
    main()
