"""Shared, versioned label-only scoring for all TLoU model families."""

import re
from collections import Counter
from dataclasses import dataclass

PARSER_VERSION = "label-only-v1"
INVALID_PREDICTION = "__INVALID__"
TASK_LABELS = {
    "emotion": ("Anger", "Empathy", "Fear", "Happy", "Neutral", "Sad", "Surprised"),
    "polarity": ("Negative", "Neutral", "Positive"),
}
WRAPPERS = (("**", "**"), ("__", "__"), ("`", "`"), ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))
FENCED_TEXT = re.compile(r"```(?:text|plaintext)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)


@dataclass(frozen=True)
class ParsedPrediction:
    label: str
    status: str


def parse_prediction(raw_prediction, valid_classes):
    classes = tuple(valid_classes)
    lookup = {label.casefold(): label for label in classes}
    if not classes or len(lookup) != len(classes) or INVALID_PREDICTION in classes:
        raise ValueError("Labels must be nonempty, unique ignoring case, and exclude the invalid sentinel")
    if raw_prediction is None:
        return ParsedPrediction(INVALID_PREDICTION, "missing_raw")
    if not isinstance(raw_prediction, str):
        raise TypeError("A raw response must be text or None; do not substitute saved predictions")
    cleaned = raw_prediction.strip()
    if not cleaned:
        return ParsedPrediction(INVALID_PREDICTION, "empty")
    if cleaned == "ERROR":
        return ParsedPrediction(INVALID_PREDICTION, "error")
    if cleaned == "DRY_RUN":
        return ParsedPrediction(INVALID_PREDICTION, "dry_run")
    fenced = FENCED_TEXT.fullmatch(cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()
    period_removed = False
    for _ in range(8):
        if cleaned.endswith(".") and not period_removed:
            cleaned = cleaned[:-1].rstrip()
            period_removed = True
            continue
        for opening, closing in WRAPPERS:
            if len(cleaned) > len(opening) + len(closing) and cleaned.startswith(opening) and cleaned.endswith(closing):
                cleaned = cleaned[len(opening):-len(closing)].strip()
                break
        else:
            break
    label = lookup.get(cleaned.casefold())
    return ParsedPrediction(label, "valid") if label else ParsedPrediction(INVALID_PREDICTION, "invalid")


def normalize_prediction(raw_prediction, valid_classes):
    return parse_prediction(raw_prediction, valid_classes).label


def score_predictions(gold_labels, predictions, valid_classes):
    gold_labels = list(gold_labels)
    predictions = list(predictions)
    classes = tuple(valid_classes)
    if not gold_labels or len(gold_labels) != len(predictions):
        raise ValueError("Gold labels and predictions must be nonempty and have equal lengths")
    if not classes or len(set(classes)) != len(classes) or INVALID_PREDICTION in classes:
        raise ValueError("Invalid class vocabulary")
    if set(gold_labels) - set(classes):
        raise ValueError("Unknown gold label")
    if set(predictions) - set(classes) - {INVALID_PREDICTION}:
        raise ValueError("Predictions must be normalized with the shared parser")
    counts = Counter(zip(gold_labels, predictions))
    report = {}
    for label in classes:
        support = sum(count for (gold, predicted), count in counts.items() if gold == label)
        predicted_count = sum(count for (gold, predicted), count in counts.items() if predicted == label)
        correct = counts[label, label]
        precision = correct / predicted_count if predicted_count else 0.0
        recall = correct / support if support else 0.0
        f1 = 2 * correct / (support + predicted_count) if support + predicted_count else 0.0
        report[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    total = len(gold_labels)
    result = {
        "rows": total,
        "accuracy": sum(counts[label, label] for label in classes) / total,
        "invalid": predictions.count(INVALID_PREDICTION),
        "report": report,
        "confusion_matrix": {
            "rows": list(classes),
            "columns": [*classes, INVALID_PREDICTION],
            "counts": [[counts[gold, predicted] for predicted in (*classes, INVALID_PREDICTION)] for gold in classes],
        },
    }
    for metric in ("precision", "recall", "f1"):
        result["macro_" + metric] = sum(values[metric] for values in report.values()) / len(classes)
        result["weighted_" + metric] = sum(values[metric] * values["support"] for values in report.values()) / total
    return result
