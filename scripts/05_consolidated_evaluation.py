#!/usr/bin/env python3
"""
05_consolidated_evaluation.py

Aggregates prediction outputs across all experiments:
  - GPT-4.1, GPT-4.1-mini, GPT-4o-mini (Zero-Shot & Fine-Tuned)
  - Gemma 4, Llama 3, Qwen and Mistral (Zero-Shot, One-Shot & Fine-Tuned)
Computes paper-ready metrics (Accuracy, Macro/Weighted Precision, Recall, F1)
and generates summary tables and plots.
"""

import os
import sys
import glob
import json
import argparse
import pandas as pd
from prediction_scoring import INVALID_PREDICTION, PARSER_VERSION, parse_prediction, score_predictions

POLARITY_CLASSES = ["Positive", "Negative", "Neutral"]
EMOTION_CLASSES = ["Anger", "Empathy", "Fear", "Happy", "Sad", "Neutral", "Surprised"]

def df_to_markdown(df):
    """
    Pure-python Markdown table generator (no tabulate dependency required).
    """
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]
    for _, row in df.iterrows():
        row_str = " | ".join(str(val) for val in row.values)
        lines.append(f"| {row_str} |")
    return "\n".join(lines)

def calculate_metrics(y_true, y_pred, labels):
    normalized = [prediction if prediction in labels else INVALID_PREDICTION for prediction in y_pred]
    metrics = score_predictions(y_true, normalized, labels)
    return {
        "Accuracy": round(metrics["accuracy"] * 100, 2),
        "Macro_Precision": round(metrics["macro_precision"] * 100, 2),
        "Macro_Recall": round(metrics["macro_recall"] * 100, 2),
        "Macro_F1": round(metrics["macro_f1"] * 100, 2),
        "Weighted_Precision": round(metrics["weighted_precision"] * 100, 2),
        "Weighted_Recall": round(metrics["weighted_recall"] * 100, 2),
        "Weighted_F1": round(metrics["weighted_f1"] * 100, 2),
        "Invalid_Count": metrics["invalid"],
        "Report_Text": json.dumps(metrics["report"], indent=2),
    }

def generate_confusion_matrix_plot(y_true, y_pred, labels, title, save_path):
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
        
        matrix_labels = [*labels, INVALID_PREDICTION]
        cm = confusion_matrix(y_true, y_pred, labels=matrix_labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=matrix_labels)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(ax=ax, cmap=plt.cm.Blues, values_format='d')
        plt.title(title, fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved confusion matrix plot: {save_path}")
    except Exception as e:
        print(f"Skipped confusion matrix plot for {title}: {e}")

def run_consolidated_evaluation(results_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    
    csv_pattern = os.path.join(results_dir, "**", "*.csv")
    result_files = glob.glob(csv_pattern, recursive=True)
    
    if not result_files:
        print(f"No result CSV files found in {results_dir}.")
        print("Run zero-shot and fine-tuning scripts first to populate results.")
        return
        
    print(f"Found {len(result_files)} result CSV files for consolidation.")
    
    table_rows = []
    
    for filepath in sorted(result_files):
        filename = os.path.basename(filepath)
        if os.path.commonpath([os.path.abspath(filepath), os.path.abspath(output_dir)]) == os.path.abspath(output_dir):
            continue
        df = pd.read_csv(filepath, keep_default_na=False)
        
        if "TRUE_LABEL" not in df.columns:
            continue
        if "PRED_RAW" not in df.columns:
            raise ValueError(f"Cannot harmonize without raw responses: {filepath}")
        if df.empty:
            continue
        if "IS_DRY_RUN" in df.columns and (~df["IS_DRY_RUN"].astype(str).str.strip().str.lower().isin(["", "0", "0.0", "false"])).any():
            print(f"Skipping dry-run output: {filepath}")
            continue
            
        y_true = df["TRUE_LABEL"].astype(str).tolist()
        
        
        if "polarity" in filename.lower():
            task = "Polarity"
            labels = POLARITY_CLASSES
        elif "emotion" in filename.lower():
            task = "Emotion"
            labels = EMOTION_CLASSES
        else:
            raise ValueError(f"Cannot determine task: {filepath}")
            
        parsed = [parse_prediction(raw, labels) for raw in df["PRED_RAW"]]
        if any(value.status == "dry_run" for value in parsed):
            print(f"Skipping dry-run responses: {filepath}")
            continue
        y_pred = [value.label for value in parsed]

        filename_lower = filename.lower()
        if "finetuned" in filename_lower or "fine_tune" in filename_lower:
            regime = "Fine-Tuned"
        elif "one_shot" in filename_lower:
            regime = "One-Shot"
        else:
            regime = "Zero-Shot"
        
        clean_name = filename.replace(".csv", "").replace("_predictions", "").replace("_results", "")
        clean_name = clean_name.replace(f"_{task.lower()}", "").replace("_zero_shot", "").replace("_one_shot", "").replace("_finetuned", "")
        model_display = clean_name.replace("gpt_", "").replace("open_models_", "").upper()
        
        metrics = calculate_metrics(y_true, y_pred, labels)
        
        row = {
            "Task": task,
            "Regime": regime,
            "Model": model_display,
            "Accuracy (%)": metrics["Accuracy"],
            "Macro F1 (%)": metrics["Macro_F1"],
            "Weighted F1 (%)": metrics["Weighted_F1"],
            "Macro Precision (%)": metrics["Macro_Precision"],
            "Macro Recall (%)": metrics["Macro_Recall"],
            "File": filename,
            "Parser": PARSER_VERSION,
            "Invalid Count": metrics["Invalid_Count"]
        }
        table_rows.append(row)
        
        plot_title = f"{model_display} ({regime}) - {task} Confusion Matrix"
        plot_path = os.path.join(fig_dir, f"cm_{task.lower()}_{model_display.lower()}_{regime.lower().replace('-', '_')}.png")
        generate_confusion_matrix_plot(y_true, y_pred, labels, plot_title, plot_path)
        
    if not table_rows:
        print("No scorable result CSV files found after filtering dry-run outputs.")
        return

    df_all = pd.DataFrame(table_rows)
    
    for task_name in ["Polarity", "Emotion"]:
        df_task = df_all[df_all["Task"] == task_name].sort_values(by=["Regime", "Macro F1 (%)"], ascending=[False, False])
        if not df_task.empty:
            csv_path = os.path.join(output_dir, f"consolidated_{task_name.lower()}_summary.csv")
            md_path = os.path.join(output_dir, f"consolidated_{task_name.lower()}_summary.md")
            
            df_task.to_csv(csv_path, index=False)
            
            sub_df = df_task[["Regime", "Model", "Accuracy (%)", "Macro F1 (%)", "Weighted F1 (%)", "Macro Precision (%)", "Macro Recall (%)"]]
            md_content = f"# Consolidated Benchmark Results: {task_name}\n\n"
            md_content += df_to_markdown(sub_df) + "\n"
            
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_content)
                
            print(f"\n--- {task_name} Benchmark Table ---")
            print(md_content)
            
    print(f"\nConsolidated evaluation completed successfully! Artifacts stored in: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Consolidated Evaluation Script for Paper Results")
    parser.add_argument("--results_dir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "results"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "consolidated"))
    
    args = parser.parse_args()
    run_consolidated_evaluation(args.results_dir, args.output_dir)

if __name__ == "__main__":
    main()
