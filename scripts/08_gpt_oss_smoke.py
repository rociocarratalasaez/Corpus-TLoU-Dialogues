#!/usr/bin/env python3
"""Validate a completed GPT-OSS final answer using the benchmark runtime."""
import argparse
import json
from pathlib import Path
from gpt_oss_runtime import MODEL_ID, MAX_NEW_TOKENS, REASONING_EFFORT, load_model, smoke_check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--output", type=Path, default=Path("results/peft_compatibility/gpt_oss_20b_inference_smoke_v2.json"))
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    if args.model_id != MODEL_ID:
        parser.error("This audited runtime is pinned to openai/gpt-oss-20b")
    if args.output.exists():
        raise FileExistsError("Use a new output path; preserve previous smoke evidence")
    model, tokenizer, metadata = load_model(local_files_only=args.local_files_only)
    generation = smoke_check(model, tokenizer)
    result = {"status": "ok", "response": generation["final"], "model_family": "gptoss20b",
              **metadata, "generation": generation, "max_new_tokens": MAX_NEW_TOKENS,
              "reasoning_effort": REASONING_EFFORT}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Completed final-answer smoke passed; saved {args.output}")


if __name__ == "__main__":
    main()
