#!/usr/bin/env python3
"""
03_open_models_zero_shot.py

Zero-shot and one-shot evaluation script for Gemma 4, Llama 3, Qwen and Mistral
open-weight models on the unified TLoU test dataset using Hugging Face Transformers.
"""

import os
import sys
import json
import argparse
import random

from prediction_scoring import PARSER_VERSION, parse_prediction
import pandas as pd

POLARITY_SYSTEM = "What is the polarity of the following text? Respond with 'Positive', 'Negative' or 'Neutral'."
EMOTION_SYSTEM = "What is the emotion of the following text? Respond with 'Anger', 'Empathy', 'Fear', 'Happy', 'Sad', 'Neutral', 'Surprised'."

POLARITY_CLASSES = ["Positive", "Negative", "Neutral"]
EMOTION_CLASSES = ["Anger", "Empathy", "Fear", "Happy", "Neutral", "Sad", "Surprised"]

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

def load_records(data_dir, split, task):
    filepath = os.path.join(data_dir, f"{split}_{task}.jsonl")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset missing at: {filepath}. Run 00_prepare_unified_datasets.py first.")
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

def extract_text_and_label(record):
    messages = record["messages"]
    user_text = next(message["content"] for message in messages if message["role"] == "user")
    label = next(message["content"] for message in messages if message["role"] == "assistant")
    return user_text, label

def select_one_shot_example(data_dir, task, example_seed=42, example_index=None):
    train_records = load_records(data_dir, "train", task)
    if not train_records:
        raise ValueError(f"Training dataset for {task} is empty.")
    if example_index is None:
        example_index = random.Random(example_seed).randrange(len(train_records))
    if not 0 <= example_index < len(train_records):
        raise ValueError(
            f"--example_index must be between 0 and {len(train_records) - 1} for task {task}."
        )
    example_text, example_label = extract_text_and_label(train_records[example_index])
    return {
        "index": example_index,
        "text": example_text,
        "label": example_label,
    }

def format_prompt(tokenizer, sys_prompt, user_text, model_family, one_shot_example=None):
    """
    Formats the conversation using tokenizer chat template if available, else standard fallback.
    """
    messages = [{"role": "system", "content": sys_prompt}]
    if one_shot_example is not None:
        messages.extend([
            {"role": "user", "content": one_shot_example["text"]},
            {"role": "assistant", "content": one_shot_example["label"]},
        ])
    messages.append({"role": "user", "content": user_text})
    if model_family == "gptoss20b":
        from gpt_oss_runtime import format_messages
        return format_messages(tokenizer, messages)
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        try:
            template_kwargs = {"tokenize": False, "add_generation_prompt": True}
            if model_family in {"qwen", "qwen35"}:
                template_kwargs["enable_thinking"] = False
            return tokenizer.apply_chat_template(messages, **template_kwargs)
        except Exception:
            pass
    fallback_parts = [f"<system>\n{sys_prompt}\n</system>"]
    if one_shot_example is not None:
        fallback_parts.extend([
            f"<user>\n{one_shot_example['text']}\n</user>",
            f"<assistant>\n{one_shot_example['label']}\n</assistant>",
        ])
    fallback_parts.extend([
        f"<user>\n{user_text}\n</user>",
        "<assistant>\n",
    ])
    return "\n".join(fallback_parts)


def run_evaluation(
    model_family,
    model_id,
    task,
    data_dir,
    output_dir,
    device="auto",
    quantization="none",
    shots=0,
    example_seed=42,
    example_index=None,
    dry_run=False,
    local_files_only=False,
    inference_backend=None,
):
    regime = "one_shot" if shots == 1 else "zero_shot"
    regime_display = "One-Shot" if shots == 1 else "Zero-Shot"
    print(f"\n==================================================")
    print(f"Running Open-Model {regime_display} | Family: {model_family} | Model ID: {model_id} | Task: {task}")
    print(f"==================================================")
    
    records = load_records(data_dir, "test", task)
    sys_prompt = POLARITY_SYSTEM if task == "polarity" else EMOTION_SYSTEM
    valid_classes = POLARITY_CLASSES if task == "polarity" else EMOTION_CLASSES
    one_shot_example = None
    if shots == 1:
        one_shot_example = select_one_shot_example(data_dir, task, example_seed, example_index)
        print(
            "One-shot example "
            f"| Train index: {one_shot_example['index']} "
            f"| Label: {one_shot_example['label']} "
            f"| Text: {one_shot_example['text']!r}"
        )
    
    if not dry_run and inference_backend is not None:
        import torch

        model, tokenizer = inference_backend
    elif not dry_run and model_family == "gptoss20b":
        from gpt_oss_runtime import MODEL_ID, load_model
        if model_id != MODEL_ID:
            raise ValueError("GPT-OSS runtime is pinned to openai/gpt-oss-20b")
        model, tokenizer, _ = load_model(local_files_only=local_files_only)
    elif not dry_run:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        except ImportError:
            print("Error: PyTorch and Transformers are required for local inference.")
            print("Run: pip install torch transformers accelerate bitsandbytes")
            sys.exit(1)
            
        print(f"Loading tokenizer & model '{model_id}'...")
        tokenizer_kwargs = {
            "trust_remote_code": True,
            "local_files_only": local_files_only,
        }
        if not local_files_only:
            tokenizer_kwargs["token"] = True
        if model_family == "ministral3":
            tokenizer_kwargs["fix_mistral_regex"] = True
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        load_kwargs = {
            "device_map": device,
            "trust_remote_code": True,
            "local_files_only": local_files_only,
        }
        if not local_files_only:
            load_kwargs["token"] = True
        if torch.cuda.is_available():
            load_kwargs["dtype"] = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
            load_kwargs["max_memory"] = {
                index: "30GiB" for index in range(torch.cuda.device_count())
            }

            if model_family == "gptoss20b":
                from transformers import Mxfp4Config

                if torch.cuda.device_count() < 2:
                    raise RuntimeError(
                        "gpt-oss-20b requires two V100 GPUs when MXFP4 is dequantized"
                    )
                load_kwargs.update(
                    {
                        "device_map": "balanced",
                        "dtype": torch.float16,
                        "max_memory": {
                            index: "28GiB"
                            for index in range(torch.cuda.device_count())
                        },
                        "quantization_config": Mxfp4Config(dequantize=True),
                    }
                )

        elif torch.backends.mps.is_available():
            load_kwargs["device_map"] = "mps"
        
        if quantization == "4bit" and model_family != "gptoss20b":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        elif quantization == "8bit" and model_family != "gptoss20b":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)    
        #if quantization == "4bit":
        #    from transformers import BitsAndBytesConfig
        #    load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        #elif quantization == "8bit":
        #    from transformers import BitsAndBytesConfig
        #    load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            
        model_loader = AutoModelForImageTextToText if model_family in MULTIMODAL_TEXT_FAMILIES else AutoModelForCausalLM
        model = model_loader.from_pretrained(model_id, **load_kwargs)
        print("\n===== DEVICE MAP =====")
        print(getattr(model, "hf_device_map", {"": str(model.device)}))
        model.eval()
        
    results = []
    print(f"Evaluating {len(records)} test samples...")
    if dry_run:
        print("DRY RUN: no model predictions will be generated and this CSV must not be scored.")
    
    for idx, item in enumerate(records):
        user_text, true_label = extract_text_and_label(item)
        
        if dry_run:
            pred_raw = "DRY_RUN"
        elif model_family == "gptoss20b":
            from gpt_oss_runtime import generate
            messages = [{"role": "system", "content": sys_prompt}]
            if one_shot_example:
                messages.extend([
                    {"role": "user", "content": one_shot_example["text"]},
                    {"role": "assistant", "content": one_shot_example["label"]},
                ])
            messages.append({"role": "user", "content": user_text})
            pred_raw = generate(model, tokenizer, messages)["final"]
        else:
            prompt_text = format_prompt(
                tokenizer,
                sys_prompt,
                user_text,
                model_family,
                one_shot_example,
            )
            inputs = tokenizer(prompt_text, return_tensors="pt")
            inputs = {k: v.to(model.get_input_embeddings().weight.device)
                for k, v in inputs.items()}
            with torch.no_grad():
                generate_kwargs = {}
                if model_family == "gptoss20b":
                    generate_kwargs["disable_compile"] = True
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    **generate_kwargs,
                )
            input_length = inputs["input_ids"].shape[-1]
            generated_ids = outputs[0][input_length:]
            if model_family == "gptoss20b":
                decoded = tokenizer.decode(generated_ids, skip_special_tokens=False)
                pred_raw = decoded.split("<|channel|>final<|message|>")[-1]
                pred_raw = pred_raw.split("<|return|>")[0].strip()
            else:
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
            "SHOT_COUNT": shots,
            "EXAMPLE_TRAIN_INDEX": one_shot_example["index"] if one_shot_example else "",
            "EXAMPLE_TEXT": one_shot_example["text"] if one_shot_example else "",
            "EXAMPLE_LABEL": one_shot_example["label"] if one_shot_example else "",
            "IS_DRY_RUN": 1 if dry_run else 0,
        })
        
        if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
            print(f"  Processed [{idx + 1}/{len(records)}] samples...")
            
    df_results = pd.DataFrame(results)
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"{model_family}_{regime}_{task}.csv")
    df_results.to_csv(out_csv, index=False)
    
    print(f"\n{regime_display} evaluation complete for {model_family} [{task}]")
    print(f"Results saved to: {out_csv}")
    if dry_run:
        print("Accuracy: not computed for dry-run output")
    else:
        acc = df_results["IS_CORRECT"].mean()
        print(f"Accuracy: {acc * 100:.2f}%")
    return out_csv

def main():
    #parser = argparse.ArgumentParser(description="Zero-Shot Evaluation for Gemma 4 & Llama 4")
    parser = argparse.ArgumentParser(description="Zero-Shot and One-Shot Evaluation for Gemma 4, Llama 3, Qwen and Mistral")
    #parser.add_argument("--model_family", type=str, default="gemma4", choices=["gemma4", "llama4", "custom"])
    parser.add_argument("--model_family", type=str, default="gemma4", choices=["gemma4", "llama3", "qwen", "mistral", "qwen35", "ministral3", "gemma4moe", "gptoss20b", "custom"])
    parser.add_argument("--model_id", type=str, default=None, help="Hugging Face Model ID or path")
    parser.add_argument("--task", type=str, default="both", choices=["polarity", "emotion", "both"])
    parser.add_argument("--data_dir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--quantization", type=str, default="none", choices=["none", "4bit", "8bit"])
    parser.add_argument("--shots", type=int, default=0, choices=[0, 1], help="Number of in-context examples")
    parser.add_argument("--example_seed", type=int, default=42, help="Seed used to select the training example")
    parser.add_argument("--example_index", type=int, default=None, help="Optional fixed index in train_<task>.jsonl")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--local_files_only", action="store_true", help="Load model and tokenizer exclusively from the local Hugging Face cache")
    
    args = parser.parse_args()
    
    if args.model_family == "custom" and not args.model_id:
        parser.error("--model_id is required when --model_family custom is used")
    model_id = args.model_id or DEFAULT_MODELS[args.model_family]
    tasks_to_run = ["polarity", "emotion"] if args.task == "both" else [args.task]
    regime = "one_shot" if args.shots == 1 else "zero_shot"
    output_dir = args.output_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", f"open_models_{regime}")
    
    for t in tasks_to_run:
        run_evaluation(
            args.model_family,
            model_id,
            t,
            args.data_dir,
            output_dir,
            args.device,
            args.quantization,
            args.shots,
            args.example_seed,
            args.example_index,
            args.dry_run,
            args.local_files_only,
        )

if __name__ == "__main__":
    main()
