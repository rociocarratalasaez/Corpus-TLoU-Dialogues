#!/usr/bin/env python3
"""Create, monitor and evaluate supervised GPT fine-tuning jobs."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from prediction_scoring import PARSER_VERSION, parse_prediction

POLARITY_SYSTEM = "What is the polarity of the following text? Respond with 'Positive', 'Negative' or 'Neutral'."
EMOTION_SYSTEM = "What is the emotion of the following text? Respond with 'Anger', 'Empathy', 'Fear', 'Happy', 'Sad', 'Neutral', 'Surprised'."
POLARITY_CLASSES = ["Positive", "Negative", "Neutral"]
EMOTION_CLASSES = ["Anger", "Empathy", "Fear", "Happy", "Sad", "Neutral", "Surprised"]

BASE_MODELS = {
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


def load_records(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]



def write_manifest(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def archive_existing_manifest(manifest_path):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    job_id = manifest.get("job_id", "unknown-job")
    history_path = manifest_path.parent / "history" / f"{manifest_path.stem}_{job_id}.json"
    write_manifest(history_path, manifest)
    return history_path


def prepare_openai_jsonl(source_path, destination_path):
    source_path = Path(source_path)
    destination_path = Path(destination_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_records(source_path)
    sanitized_records = []
    for index, record in enumerate(records, start=1):
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{source_path}: example {index} has no valid messages list")
        for message in messages:
            if set(message) != {"role", "content"}:
                raise ValueError(
                    f"{source_path}: example {index} contains invalid message keys {sorted(message)}"
                )
            if message["role"] not in {"system", "user", "assistant"}:
                raise ValueError(
                    f"{source_path}: example {index} contains invalid role {message['role']!r}"
                )
            if not isinstance(message["content"], str):
                raise ValueError(f"{source_path}: example {index} contains non-text content")
        sanitized_records.append({"messages": messages})

    temporary_path = destination_path.with_suffix(destination_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for record in sanitized_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(destination_path)
    return {
        "path": str(destination_path),
        "record_count": len(sanitized_records),
        "source_sha256": file_sha256(source_path),
        "upload_sha256": file_sha256(destination_path),
    }


def create_job(
    client,
    base_model,
    task,
    data_dir,
    manifest_path,
    n_epochs=3,
    batch_size=8,
    learning_rate_multiplier=2.0,
    seed=42,
):
    local_submission_started_at = utc_now_iso()
    source_train_path = Path(data_dir) / f"train_{task}.jsonl"
    source_validation_path = Path(data_dir) / f"val_{task}.jsonl"
    if not source_train_path.exists() or not source_validation_path.exists():
        raise FileNotFoundError("Training or validation JSONL files are missing")

    archived_manifest = archive_existing_manifest(manifest_path)
    if archived_manifest:
        print(f"Archived previous manifest at {archived_manifest}")

    upload_dir = Path(manifest_path).parent / "upload_data"
    train_info = prepare_openai_jsonl(
        source_train_path,
        upload_dir / f"train_{task}.jsonl",
    )
    validation_info = prepare_openai_jsonl(
        source_validation_path,
        upload_dir / f"val_{task}.jsonl",
    )
    train_path = Path(train_info["path"])
    validation_path = Path(validation_info["path"])

    with train_path.open("rb") as handle:
        training_file = client.files.create(file=handle, purpose="fine-tune")
    with validation_path.open("rb") as handle:
        validation_file = client.files.create(file=handle, purpose="fine-tune")

    model_id = BASE_MODELS[base_model]
    hyperparameters = {
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "learning_rate_multiplier": learning_rate_multiplier,
    }
    job = client.fine_tuning.jobs.create(
        training_file=training_file.id,
        validation_file=validation_file.id,
        model=model_id,
        method={
            "type": "supervised",
            "supervised": {"hyperparameters": hyperparameters},
        },
        seed=seed,
        metadata={"study": "tlou_v2", "model_alias": base_model, "task": task},
        suffix=f"tlou-{task}",
    )
    manifest = {
        "job_id": job.id,
        "status": job.status,
        "base_model_alias": base_model,
        "base_model_id": model_id,
        "task": task,
        "training_file_id": training_file.id,
        "validation_file_id": validation_file.id,
        "hyperparameters": hyperparameters,
        "seed": seed,
        "fine_tuned_model": job.fine_tuned_model,
        "created_at": job.created_at,
        "created_at_utc": epoch_to_iso(job.created_at),
        "local_submission_started_at_utc": local_submission_started_at,
        "local_submission_finished_at_utc": utc_now_iso(),
        "dataset_files": {
            "train": train_info,
            "validation": validation_info,
        },
        "dataset_sha256": {
            "train_source": file_sha256(source_train_path),
            "validation_source": file_sha256(source_validation_path),
            "test": file_sha256(Path(data_dir) / f"test_{task}.jsonl"),
        },
    }
    write_manifest(manifest_path, manifest)
    print(f"Created fine-tuning job {job.id}; manifest={manifest_path}")
    return job


def load_job_events(client, job_id):
    events = client.fine_tuning.jobs.list_events(
        fine_tuning_job_id=job_id,
        limit=100,
    )
    return [event.model_dump(mode="json") for event in events]


def find_event_time(events, message_fragment):
    matching = [
        event.get("created_at")
        for event in events
        if message_fragment.casefold() in event.get("message", "").casefold()
    ]
    return epoch_to_iso(min(matching)) if matching else None


def wait_for_job(client, job_id, manifest_path, poll_seconds=60, timeout_hours=24):
    deadline = time.time() + timeout_hours * 3600
    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        print(f"job={job.id} status={job.status} fine_tuned_model={job.fine_tuned_model}")
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        manifest.update(
            {
                "status": job.status,
                "fine_tuned_model": job.fine_tuned_model,
                "finished_at": job.finished_at,
                "finished_at_utc": epoch_to_iso(job.finished_at),
                "trained_tokens": job.trained_tokens,
                "error": job.error.model_dump(mode="json") if job.error else None,
            }
        )
        write_manifest(manifest_path, manifest)
        if job.status == "succeeded":
            events = load_job_events(client, job_id)
            manifest["events"] = events
            manifest["training_started_at_utc"] = find_event_time(events, "fine-tuning job started")
            manifest["fine_tuned_model_created_at_utc"] = find_event_time(
                events, "new fine-tuned model created"
            )
            manifest["job_completed_event_at_utc"] = find_event_time(
                events, "successfully completed"
            )
            write_manifest(manifest_path, manifest)
            return job
        if job.status in {"failed", "cancelled"}:
            raise RuntimeError(f"Fine-tuning job ended with status {job.status}: {job.error}")
        if time.time() >= deadline:
            raise TimeoutError(f"Timed out waiting for {job_id}; the OpenAI job may still be running")
        time.sleep(poll_seconds)


def evaluate_model(
    client,
    fine_tuned_model,
    base_model,
    task,
    data_dir,
    output_dir,
    manifest_path=None,
):
    records = load_records(Path(data_dir) / f"test_{task}.jsonl")
    system_prompt = POLARITY_SYSTEM if task == "polarity" else EMOTION_SYSTEM
    valid_classes = POLARITY_CLASSES if task == "polarity" else EMOTION_CLASSES
    evaluation_started_at = utc_now_iso()
    evaluation_started = time.perf_counter()
    results = []

    for index, record in enumerate(records):
        messages = record["messages"]
        text = next(message["content"] for message in messages if message["role"] == "user")
        true_label = next(message["content"] for message in messages if message["role"] == "assistant")
        raw_prediction = "ERROR"
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        request_started_at = utc_now_iso()
        request_started = time.perf_counter()
        api_created_at = None
        attempts = 0
        for attempt in range(5):
            attempts = attempt + 1
            try:
                response = client.chat.completions.create(
                    model=fine_tuned_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text},
                    ],
                    temperature=0.0,
                    max_tokens=20,
                )
                raw_prediction = response.choices[0].message.content.strip()
                usage = response_usage(response)
                api_created_at = epoch_to_iso(response.created)
                break
            except Exception as exc:
                if attempt == 4:
                    print(f"Sample {index} failed: {exc}", file=sys.stderr)
                else:
                    time.sleep(min(30, 2**attempt))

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
                "FINE_TUNED_MODEL": fine_tuned_model,
                "INPUT_TOKENS": usage["input_tokens"],
                "OUTPUT_TOKENS": usage["output_tokens"],
                "TOTAL_TOKENS": usage["total_tokens"],
                "REQUEST_ATTEMPTS": attempts,
                "REQUEST_STARTED_AT_UTC": request_started_at,
                "REQUEST_FINISHED_AT_UTC": utc_now_iso(),
                "API_CREATED_AT_UTC": api_created_at,
                "LATENCY_SECONDS": round(time.perf_counter() - request_started, 6),
                "IS_DRY_RUN": 0,
            }
        )
        if (index + 1) % 50 == 0 or index + 1 == len(records):
            print(f"Processed {index + 1}/{len(records)}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"gpt_{base_model}_finetuned_{task}.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    evaluation_finished_at = utc_now_iso()
    evaluation_duration_seconds = round(time.perf_counter() - evaluation_started, 6)
    evaluation_summary = {
        "model_alias": base_model,
        "fine_tuned_model": fine_tuned_model,
        "task": task,
        "sample_count": len(results),
        "parser_version": PARSER_VERSION,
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
    summary_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
    write_manifest(summary_path, evaluation_summary)
    if manifest_path and Path(manifest_path).exists():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        manifest["evaluation"] = evaluation_summary
        manifest["local_workflow_finished_at_utc"] = evaluation_finished_at
        write_manifest(manifest_path, manifest)
    accuracy = sum(row["IS_CORRECT"] for row in results) / len(results)
    print(f"Saved {output_path}; accuracy={100 * accuracy:.2f}%")
    print(f"Saved {summary_path}; total_tokens={evaluation_summary['usage']['total_tokens']}")
    return output_path


def get_client(api_key=None):
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required")
    from openai import OpenAI

    return OpenAI(api_key=key)


def main():
    parser = argparse.ArgumentParser(description="OpenAI supervised fine-tuning for TLoU")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["create_job", "status", "evaluate", "create_wait_evaluate", "wait_evaluate"],
    )
    parser.add_argument("--base_model", default="gpt-4.1-mini", choices=list(BASE_MODELS))
    parser.add_argument("--task", default="polarity", choices=["polarity", "emotion"])
    parser.add_argument("--job_id")
    parser.add_argument("--ft_model_id")
    parser.add_argument("--data_dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
    parser.add_argument("--output_dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "gpt_finetuned"))
    parser.add_argument("--jobs_dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "jobs"))
    parser.add_argument("--api_key")
    parser.add_argument("--n_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate_multiplier", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--poll_seconds", type=int, default=60)
    parser.add_argument("--timeout_hours", type=float, default=24)
    args = parser.parse_args()

    client = get_client(args.api_key)
    manifest_path = Path(args.jobs_dir) / f"{args.base_model}_{args.task}.json"

    if args.mode in {"create_job", "create_wait_evaluate"}:
        job = create_job(
            client,
            args.base_model,
            args.task,
            args.data_dir,
            manifest_path,
            args.n_epochs,
            args.batch_size,
            args.learning_rate_multiplier,
            args.seed,
        )
        if args.mode == "create_job":
            return
        args.job_id = job.id

    if args.mode == "status":
        if not args.job_id:
            raise ValueError("--job_id is required for status mode")
        print(client.fine_tuning.jobs.retrieve(args.job_id).model_dump_json(indent=2))
        return

    if args.mode in {"wait_evaluate", "create_wait_evaluate"}:
        if not args.job_id:
            raise ValueError("--job_id is required for wait_evaluate mode")
        job = wait_for_job(
            client,
            args.job_id,
            manifest_path,
            args.poll_seconds,
            args.timeout_hours,
        )
        args.ft_model_id = job.fine_tuned_model

    if args.mode in {"evaluate", "wait_evaluate", "create_wait_evaluate"}:
        if not args.ft_model_id:
            raise ValueError("--ft_model_id is required for evaluate mode")
        evaluate_model(
            client,
            args.ft_model_id,
            args.base_model,
            args.task,
            args.data_dir,
            args.output_dir,
            manifest_path,
        )


if __name__ == "__main__":
    main()
