#!/usr/bin/env python3
"""Emit article table sources as JSON for review before applying file edits."""

import argparse
import json

from prediction_scoring import PARSER_VERSION

OPEN_MODELS = [
    ("gemma4", "Gemma 4 12B", "Gemma 4\\\\12B"),
    ("llama3", "Llama 3.1 8B", "Llama 3.1\\\\8B"),
    ("qwen", "Qwen 3 8B", "Qwen 3\\\\8B"),
    ("mistral", "Mistral 7B", "Mistral\\\\7B"),
    ("qwen35", "Qwen 3.5 9B", "Qwen 3.5\\\\9B"),
    ("ministral3", "Ministral 3 8B", "Ministral 3\\\\8B"),
    ("gemma4moe", "Gemma 4 26B-A4B", "Gemma 4\\\\26B-A4B"),
]
GPT_MODELS = [("gpt-4o-mini", "GPT-4o-mini"), ("gpt-4.1-mini", "GPT-4.1-mini"), ("gpt-4.1", "GPT-4.1")]


def row(cells):
    return " & ".join(str(cell) for cell in cells) + " \\\\\n"


def percent(value):
    return f"{value * 100:.2f}"


def render_tables(metrics, baseline=None):
    if metrics["parser_version"] != PARSER_VERSION:
        raise ValueError("Parser version mismatch")
    runs = {(run["model"], run["task"], run["regime"]): run for run in metrics["runs"]}
    if len(runs) != len(metrics["runs"]):
        raise ValueError("Duplicate experiment identities")
    output = {}
    previous = (baseline or {}).get("values", {})

    def cell(run, field, value):
        text = percent(value)
        key = "|".join((run["model"], run["task"], run["regime"], field))
        return text if previous.get(key) == text else "\\rev{" + text + "}"

    summary = ""
    for task in ("emotion", "polarity"):
        summary += "\\begin{table*}[pos=t]\n\\centering\n"
        summary += "\\caption{\\rev{" + task.capitalize() + " classification on the shared test set ($n=309$), rescored from raw responses with \\texttt{" + PARSER_VERSION + "}. Values are percentages; Acc.\\ denotes accuracy and M-F1 macro-F1. Invalid responses count as errors. A dash denotes unavailable homogeneous GPT fine-tuning results. Fine-tuned and prompted models have different training exposure.}}\n"
        summary += "\\label{tab:" + task + "-summary}\n\\small\n\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        summary += row(["Model", "\\multicolumn{2}{c}{Zero-shot}", "\\multicolumn{2}{c}{One-shot}", "\\multicolumn{2}{c}{Fine-tuned}"])
        summary += "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
        summary += row(["", "Acc.", "M-F1", "Acc.", "M-F1", "Acc.", "M-F1"]) + "\\midrule\n"
        for model_info in [*GPT_MODELS, *OPEN_MODELS]:
            model, name = model_info[:2]
            cells = ["\\rev{" + name + "}" if model == "gemma4moe" else name]
            for regime in ("zero_shot", "one_shot", "finetuned"):
                if model.startswith("gpt-") and regime == "finetuned" and (model, task, regime) not in runs:
                    cells.extend(["\\rev{---}", "\\rev{---}"])
                else:
                    run = runs[model, task, regime]
                    cells.extend([cell(run, "accuracy", run["accuracy"]), cell(run, "macro.f1", run["macro_f1"])])
            summary += row(cells)
            if model == "gpt-4.1":
                summary += "\\midrule\n"
        summary += "\\bottomrule\n\\end{tabular}\n\\end{table*}\n\n"
        detail = ""
        groups = [(regime, "Open-weight models, " + regime.replace("_", "-"), [(runs[model, task, regime], short) for model, name, short in OPEN_MODELS]) for regime in ("zero_shot", "one_shot", "finetuned")]
        groups.append(("gpt", "GPT models, zero-shot and one-shot", [(runs[model, task, regime], name + "\\\\" + regime.replace("_", "-").capitalize()) for regime in ("zero_shot", "one_shot") for model, name in GPT_MODELS]))
        for identity, title, columns in groups:
            detail += "\\begin{table}[pos=!htbp]\n\\centering\n"
            detail += "\\caption{\\rev{" + task.capitalize() + ": " + title + ". Precision, recall, F1, and accuracy are percentages. Support counts gold test instances. Invalid counts are raw responses rejected by \\texttt{" + PARSER_VERSION + "} (Section~\\ref{sec:scoring}).}}\n"
            detail += "\\label{tab:" + task + "-" + identity + "-detail}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{ll" + "r" * len(columns) + "}\n\\toprule\n"
            detail += row(["\\rev{Class (support)}", "Metric", *[("\\rev{" if identity == "gpt" or run["model"] == "gemma4moe" else "") + "\\shortstack{" + header + "}" + ("}" if identity == "gpt" or run["model"] == "gemma4moe" else "") for run, header in columns]]) + "\\midrule\n"
            for label, values in columns[0][0]["report"].items():
                display = "Empathy/Trust" if label == "Empathy" else label
                for index, metric in enumerate(("precision", "recall", "f1")):
                    detail += row(["\\multirow{3}{*}{" + display + " \\rev{(" + str(values["support"]) + ")}}" if index == 0 else "", "F1" if metric == "f1" else metric.capitalize(), *[cell(run, label + "." + metric, run["report"][label][metric]) for run, header in columns]])
                detail += "\\midrule\n"
            for average in ("macro", "weighted"):
                for index, metric in enumerate(("precision", "recall", "f1")):
                    detail += row(["\\multirow{3}{*}{" + average.capitalize() + " average}" if index == 0 else "", "F1" if metric == "f1" else metric.capitalize(), *[cell(run, average + "." + metric, run[average + "_" + metric]) for run, header in columns]])
                detail += "\\midrule\n"
            detail += row(["Global \\rev{(309)}", "Accuracy", *[cell(run, "accuracy", run["accuracy"]) for run, header in columns]])
            detail += row(["\\rev{Invalid outputs}", "\\rev{Count}", *["\\rev{" + str(run["invalid"]) + "}" for run, header in columns]])
            detail += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        output["Sections/nueva_tabla_" + ("emociones" if task == "emotion" else "polaridad") + ".tex"] = detail
    output["Sections/results_summary.tex"] = summary.rstrip() + "\n"
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--baseline_table_values", required=True)
    args = parser.parse_args()
    with open(args.metrics, encoding="utf-8") as handle:
        metrics = json.load(handle)
    with open(args.baseline_table_values, encoding="utf-8") as handle:
        baseline = json.load(handle)
    print(json.dumps(render_tables(metrics, baseline), ensure_ascii=False))


if __name__ == "__main__":
    main()
