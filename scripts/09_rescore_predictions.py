#!/usr/bin/env python3
"""Rescore an explicit audited inventory without inference or changing originals."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from prediction_scoring import INVALID_PREDICTION, PARSER_VERSION, TASK_LABELS, parse_prediction, score_predictions


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identify_run(path, task):
    name = path.stem.removesuffix("_" + task)
    for regime in ("zero_shot", "one_shot", "finetuned"):
        suffix = "_" + regime
        if name.endswith(suffix):
            return name.removesuffix(suffix).removeprefix("gpt_"), regime
    raise ValueError(f"Cannot identify regime: {path}")


def rescore_inventory(manifest_path, workspace, data_dir, output_dir):
    workspace = workspace.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}; choose a new output directory")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("runs"):
        raise ValueError("The manifest has no runs")
    expected = {}
    for task in TASK_LABELS:
        for split in ("train", "val", "test"):
            path = data_dir / f"{split}_{task}.jsonl"
            if sha256(path) != manifest["datasets"][f"{split}_{task}"]["sha256"]:
                raise ValueError(f"Dataset hash mismatch: {path}")
            if split == "test":
                records = [json.loads(line)["messages"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                expected[task] = [(next(message["content"] for message in record if message["role"] == "user"), next(message["content"] for message in record if message["role"] == "assistant")) for record in records]
    prepared = []
    seen = set()
    for previous in manifest["runs"]:
        task = previous["task"]
        labels = TASK_LABELS[task]
        source = (workspace / previous["file"]).resolve()
        if not source.is_relative_to(workspace):
            raise ValueError("Source is outside the workspace")
        if sha256(source) != previous["sha256"]:
            raise ValueError(f"Source hash mismatch: {source}")
        with source.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not {"MESSAGE", "TRUE_LABEL", "PRED_RAW", "PREDICTION"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing raw responses or required columns: {source}")
            rows = list(reader)
        if [(row["MESSAGE"], row["TRUE_LABEL"]) for row in rows] != expected[task]:
            raise ValueError(f"Test texts, labels or ordering differ: {source}")
        model, regime = identify_run(source, task)
        identity = (model, task, regime)
        if identity in seen:
            raise ValueError(f"Duplicate run: {identity}")
        seen.add(identity)
        changes = []
        for index, row in enumerate(rows):
            dry_flag = str(row.get("IS_DRY_RUN", "0")).strip().casefold()
            if dry_flag not in ("", "0", "0.0", "false"):
                raise ValueError(f"Dry-run or unknown dry-run flag in {source}, row {index}")
            if row["PRED_RAW"] is None:
                raise ValueError(f"Raw response not recorded in {source}, row {index}")
            parsed = parse_prediction(row["PRED_RAW"], labels)
            if parsed.status == "dry_run":
                raise ValueError(f"Dry-run response in {source}, row {index}")
            legacy = row["PREDICTION"]
            old_correct = int(legacy == row["TRUE_LABEL"])
            new_correct = int(parsed.label == row["TRUE_LABEL"])
            row.update({"LEGACY_PREDICTION": legacy, "LEGACY_IS_CORRECT": old_correct, "PREDICTION": parsed.label, "IS_CORRECT": new_correct, "PREDICTION_STATUS": parsed.status, "PARSER_VERSION": PARSER_VERSION})
            if legacy != parsed.label:
                changes.append({"model": model, "task": task, "regime": regime, "test_index": index, "gold": row["TRUE_LABEL"], "legacy_prediction": legacy, "prediction": parsed.label, "status": parsed.status, "old_correct": old_correct, "new_correct": new_correct, "raw_response": row["PRED_RAW"]})
        gold = [row["TRUE_LABEL"] for row in rows]
        legacy_predictions = [row["LEGACY_PREDICTION"] if row["LEGACY_PREDICTION"] in labels else INVALID_PREDICTION for row in rows]
        legacy_metrics = score_predictions(gold, legacy_predictions, labels)
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            if abs(legacy_metrics[metric] - previous[metric]) > 1e-12:
                raise ValueError(f"Legacy metric mismatch: {source}, {metric}")
        metrics = score_predictions(gold, [row["PREDICTION"] for row in rows], labels)
        relative = Path("predictions") / source.parent.name / source.name
        run = {
            "file": str(output_dir / relative),
            "source_file": str(source.relative_to(workspace)),
            "source_sha256": previous["sha256"],
            "task": task, "model": model, "regime": regime,
            "matches_test": True, "dry_rows": 0,
            "parser_version": PARSER_VERSION,
            "status_counts": dict(Counter(row["PREDICTION_STATUS"] for row in rows)),
            "changed_predictions": len(changes),
            "changed_correctness": sum(change["old_correct"] != change["new_correct"] for change in changes),
            "legacy": legacy_metrics,
            **metrics,
        }
        prepared.append((relative, rows, run, changes))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rescore-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "output"
        staging.mkdir()
        summaries = []
        all_changes = []
        for relative, rows, run, changes in prepared:
            path = staging / relative
            write_csv(path, rows)
            run["sha256"] = sha256(path)
            legacy = run["legacy"]
            summaries.append({
                "model": run["model"], "task": run["task"], "regime": run["regime"],
                "n": run["rows"], "parser": PARSER_VERSION,
                "accuracy_before_pct": legacy["accuracy"] * 100,
                "accuracy_after_pct": run["accuracy"] * 100,
                "accuracy_delta_pp": (run["accuracy"] - legacy["accuracy"]) * 100,
                "macro_f1_before_pct": legacy["macro_f1"] * 100,
                "macro_f1_after_pct": run["macro_f1"] * 100,
                "macro_f1_delta_pp": (run["macro_f1"] - legacy["macro_f1"]) * 100,
                "invalid_before": legacy["invalid"], "invalid_after": run["invalid"],
                "changed_predictions": run["changed_predictions"],
                "changed_correctness": run["changed_correctness"],
            })
            all_changes.extend(changes)
        write_csv(staging / "comparison.csv", summaries)
        if all_changes:
            write_csv(staging / "changed_rows.csv", all_changes)
        report = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "parser_version": PARSER_VERSION,
            "inventory_sha256": sha256(manifest_path),
            "parser_sha256": sha256(Path(__file__).with_name("prediction_scoring.py")),
            "datasets": manifest["datasets"],
            "runs": [run for relative, rows, run, changes in prepared],
        }
        (staging / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if output_dir.exists():
            raise FileExistsError(f"Output appeared during scoring: {output_dir}")
        staging.rename(output_dir)
    print(f"Rescored {len(prepared)} runs / {sum(run['rows'] for _, _, run, _ in prepared)} predictions with {PARSER_VERSION}")
    print(f"Changed predictions: {len(all_changes)}; changed correctness: {sum(row['old_correct'] != row['new_correct'] for row in all_changes)}")
    print(f"Results: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--data_dir", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    rescore_inventory(args.manifest, args.workspace, args.data_dir or args.workspace / "data", args.output_dir)


if __name__ == "__main__":
    main()
