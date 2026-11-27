"""Publish only a complete, verified Scout evaluation, without overwriting results."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def publish(run_dir, output_dir, task):
    audit = json.loads((run_dir / "evaluate_audit.json").read_text())
    if (audit["status"] != "completed" or audit["task"] != task
            or audit["stage"] != "evaluate" or audit["rows_completed"] != 309):
        raise ValueError("Only completed full evaluations can be published")
    source = run_dir / f"llama4scout_finetuned_{task}.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != audit["csv_sha256"]:
        raise ValueError("Evaluation CSV hash mismatch")
    with source.open(newline="") as handle:
        if len(list(csv.DictReader(handle))) != 309:
            raise ValueError("Incomplete evaluation CSV")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in (source.with_suffix(".csv.metadata.json"), source):
        destination = output_dir / path.name
        if destination.exists():
            if destination.read_bytes() != path.read_bytes():
                raise FileExistsError(destination)
        else:
            os.link(path, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--task", choices=("emotion", "polarity"), required=True)
    arguments = parser.parse_args()
    publish(arguments.run_dir, arguments.output_dir, arguments.task)
