#!/usr/bin/env python3
"""Zero-shot and one-shot evaluation for the GPT models used in the study."""

import argparse
import csv
import hashlib
import json
import os
import random

from prediction_scoring import PARSER_VERSION, parse_prediction
import sys
import time
from datetime import datetime, timezone

POLARITY_SYSTEM = "What is the polarity of the following text? Respond with 'Positive', 'Negative' or 'Neutral'."
EMOTION_SYSTEM = "What is the emotion of the following text? Respond with 'Anger', 'Empathy', 'Fear', 'Happy', 'Sad', 'Neutral', 'Surprised'."

POLARITY_CLASSES = ["Positive", "Negative", "Neutral"]
EMOTION_CLASSES = ["Anger", "Empathy", "Fear", "Happy", "Neutral", "Sad", "Surprised"]

GPT_MODELS = {
    "gpt-4.1": "gpt-4.1-2025-04-14",
    "gpt-4.1-mini": "gpt-4.1-mini-2025-04-14",
    "gpt-4o-mini": "gpt-4o-mini-2024-07-18",
}


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def epoch_to_iso(value):
    if value is None:
        return None
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def response_usage(response):
    usage = response.usage
    return {
        "input_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
        "total_tokens": usage.total_tokens if usage else 0,
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(data_dir, split, task):
    path = os.path.join(data_dir, f"{split}_{task}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def extract_text_and_label(record):
    messages = record["messages"]
    text = next(message["content"] for message in messages if message["role"] == "user")
    label = next(message["content"] for message in messages if message["role"] == "assistant")
    return text, label


def select_one_shot_example(data_dir, task, seed=42, example_index=None):
    records = load_records(data_dir, "train", task)
    if example_index is None:
        example_index = random.Random(seed).randrange(len(records))
    if not 0 <= example_index < len(records):
        raise ValueError(f"example_index must be between 0 and {len(records) - 1}")
    text, label = extract_text_and_label(records[example_index])
    return {"index": example_index, "text": text, "label": label}



def call_openai(client, model_id, system_prompt, text, example=None, max_retries=5):
    messages = [{"role": "system", "content": system_prompt}]
    if example is not None:
        messages.extend(
            [
                {"role": "user", "content": example["text"]},
                {"role": "assistant", "content": example["label"]},
            ]
        )
    messages.append({"role": "user", "content": text})

    request_started_at = utc_now_iso()
    started = time.perf_counter()
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=0.0,
                max_tokens=20,
            )
            return {
                "text": response.choices[0].message.content.strip(),
                "attempts": attempt + 1,
                "request_started_at": request_started_at,
                "request_finished_at": utc_now_iso(),
                "latency_seconds": round(time.perf_counter() - started, 6),
                "api_created_at": epoch_to_iso(response.created),
                **response_usage(response),
            }
        except Exception as exc:
            if attempt == max_retries - 1:
                print(f"Request failed after {max_retries} attempts: {exc}", file=sys.stderr)
                return {
                    "text": "ERROR",
                    "attempts": max_retries,
                    "request_started_at": request_started_at,
                    "request_finished_at": utc_now_iso(),
                    "latency_seconds": round(time.perf_counter() - started, 6),
                    "api_created_at": None,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                }
            time.sleep(min(30, 2**attempt))


def run_evaluation(
    model_alias,
    task,
    data_dir,
    output_dir,
    shots=0,
    example_seed=42,
    example_index=None,
    api_key=None,
    dry_run=False,
):
    model_id = GPT_MODELS[model_alias]
    regime = "one_shot" if shots == 1 else "zero_shot"
    records = load_records(data_dir, "test", task)
    system_prompt = POLARITY_SYSTEM if task == "polarity" else EMOTION_SYSTEM
    valid_classes = POLARITY_CLASSES if task == "polarity" else EMOTION_CLASSES
    example = select_one_shot_example(data_dir, task, example_seed, example_index) if shots else None

    print(f"GPT {regime} | model={model_id} | task={task} | samples={len(records)}")
    if example:
        print(f"Example train index={example['index']} label={example['label']} text={example['text']!r}")

    client = None
    if not dry_run:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is required; refusing to create simulated results")
        from openai import OpenAI

        client = OpenAI(api_key=key)

    evaluation_started_at = utc_now_iso()
    evaluation_started = time.perf_counter()
    results = []
    for index, record in enumerate(records):
        text, true_label = extract_text_and_label(record)
        call_result = (
            {
                "text": "DRY_RUN",
                "attempts": 0,
                "request_started_at": None,
                "request_finished_at": None,
                "latency_seconds": 0.0,
                "api_created_at": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }
            if dry_run
            else call_openai(client, model_id, system_prompt, text, example)
        )
        raw_prediction = call_result["text"]
        parsed = parse_prediction(raw_prediction, valid_classes)
        prediction = parsed.label
        results.append(
            {
                "Index": index,
                "MESSAGE": text,
                "TRUE_LABEL": true_label,
                "PRED_RAW": raw_prediction,
                "PREDICTION": prediction,
                "PREDICTION_STATUS": parsed.status,
                "PARSER_VERSION": PARSER_VERSION,
                "IS_CORRECT": int(prediction == true_label),
                "SHOT_COUNT": shots,
                "EXAMPLE_TRAIN_INDEX": example["index"] if example else "",
                "EXAMPLE_TEXT": example["text"] if example else "",
                "EXAMPLE_LABEL": example["label"] if example else "",
                "INPUT_TOKENS": call_result["input_tokens"],
                "OUTPUT_TOKENS": call_result["output_tokens"],
                "TOTAL_TOKENS": call_result["total_tokens"],
                "REQUEST_ATTEMPTS": call_result["attempts"],
                "REQUEST_STARTED_AT_UTC": call_result["request_started_at"],
                "REQUEST_FINISHED_AT_UTC": call_result["request_finished_at"],
                "API_CREATED_AT_UTC": call_result["api_created_at"],
                "LATENCY_SECONDS": call_result["latency_seconds"],
                "IS_DRY_RUN": int(dry_run),
            }
        )
        if (index + 1) % 50 == 0 or index + 1 == len(records):
            print(f"Processed {index + 1}/{len(records)}")

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"gpt_{model_alias}_{regime}_{task}.csv")
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    metadata_path = f"{output_path}.metadata.json"
    test_path = os.path.join(data_dir, f"test_{task}.jsonl")
    evaluation_finished_at = utc_now_iso()
    evaluation_duration_seconds = round(time.perf_counter() - evaluation_started, 6)
    metadata = {
        "model_alias": model_alias,
        "model_id": model_id,
        "task": task,
        "regime": regime,
        "sample_count": len(records),
        "parser_version": PARSER_VERSION,
        "test_file": os.path.abspath(test_path),
        "test_sha256": file_sha256(test_path),
        "example_seed": example_seed if shots else None,
        "example_train_index": example["index"] if example else None,
        "train_sha256": (
            file_sha256(os.path.join(data_dir, f"train_{task}.jsonl")) if shots else None
        ),
        "evaluation_started_at_utc": evaluation_started_at,
        "evaluation_finished_at_utc": evaluation_finished_at,
        "evaluation_duration_seconds": evaluation_duration_seconds,
        "usage": {
            "input_tokens": sum(row["INPUT_TOKENS"] for row in results),
            "output_tokens": sum(row["OUTPUT_TOKENS"] for row in results),
            "total_tokens": sum(row["TOTAL_TOKENS"] for row in results),
            "requests": len(results),
            "failed_requests": sum(row["PREDICTION_STATUS"] == "error" for row in results),
        },
    }
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    if dry_run:
        print(f"Dry-run output saved to {output_path}; no accuracy computed")
    else:
        accuracy = sum(row["IS_CORRECT"] for row in results) / len(results)
        print(f"Results saved to {output_path}; accuracy={100 * accuracy:.2f}%")
        print(f"Metadata saved to {metadata_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="GPT zero-shot and one-shot evaluation")
    parser.add_argument("--model", default="all", choices=[*GPT_MODELS, "all"])
    parser.add_argument("--task", default="both", choices=["polarity", "emotion", "both"])
    parser.add_argument("--shots", type=int, default=0, choices=[0, 1])
    parser.add_argument("--example_seed", type=int, default=42)
    parser.add_argument("--example_index", type=int)
    parser.add_argument("--data_dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
    parser.add_argument("--output_dir")
    parser.add_argument("--api_key")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    regime = "one_shot" if args.shots else "zero_shot"
    output_dir = args.output_dir or os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", f"gpt_{regime}")
    models = list(GPT_MODELS) if args.model == "all" else [args.model]
    tasks = ["polarity", "emotion"] if args.task == "both" else [args.task]
    for model in models:
        for task in tasks:
            run_evaluation(
                model,
                task,
                args.data_dir,
                output_dir,
                args.shots,
                args.example_seed,
                args.example_index,
                args.api_key,
                args.dry_run,
            )


if __name__ == "__main__":
    main()
