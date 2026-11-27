#!/usr/bin/env python3
"""
00_prepare_unified_datasets.py

Generates reproducible, unified Train (70%), Validation (15%), and Test (15%) splits
from the TLoU Corpus Excel dataset. All models (GPT-4.1, GPT-4.1-mini, GPT-4o-mini, Gemma 4, Llama 3)
will evaluate and fine-tune on these EXACT identical dataset splits.
"""

import os
import json
import random
import argparse
import pandas as pd
from collections import Counter, defaultdict

POLARITY_SYSTEM_PROMPT = "What is the polarity of the following text? Respond with 'Positive', 'Negative' or 'Neutral'."
EMOTION_SYSTEM_PROMPT = "What is the emotion of the following text? Respond with 'Anger', 'Empathy', 'Fear', 'Happy', 'Sad', 'Neutral', 'Surprised'."

VALID_POLARITIES = ["Positive", "Negative", "Neutral"]
VALID_EMOTIONS = ["Anger", "Empathy", "Fear", "Happy", "Neutral", "Sad", "Surprised"]

def stratified_split(df, strat_col, seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    """
    Performs deterministic stratified split into Train, Val, Test using pure pandas & random.
    """
    rng = random.Random(seed)
    
    # Group indices by stratification key
    groups = defaultdict(list)
    for idx, key in enumerate(df[strat_col]):
        groups[key].append(idx)
        
    train_indices, val_indices, test_indices = [], [], []
    
    for key, idxs in groups.items():
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        # Ensure at least 1 example in train if group size >= 1
        if n_train == 0 and n > 0:
            n_train = 1
        n_test = n - n_train - n_val
        if n_test < 0:
            n_val = n - n_train
            n_test = 0
            
        train_indices.extend(idxs[:n_train])
        val_indices.extend(idxs[n_train:n_train + n_val])
        test_indices.extend(idxs[n_train + n_val:])
        
    # Shuffle final index order for each split
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    
    return df.iloc[train_indices].copy(), df.iloc[val_indices].copy(), df.iloc[test_indices].copy()

def prepare_splits(excel_path, output_dir, seed=42):
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Input excel file not found at: {excel_path}")
        
    print(f"Loading corpus from: {excel_path}")
    df = pd.read_excel(excel_path)
    print(f"Total samples loaded: {len(df)}")
    
    # Clean text and targets
    df['Text'] = df['Text'].astype(str).str.strip()
    df['Polarity'] = df['Polarity'].astype(str).str.strip()
    df['Emotions'] = df['Emotions'].astype(str).str.strip()
    
    # Combine Polarity and Emotions for joint stratification
    df['strat_key'] = df['Polarity'] + "_" + df['Emotions']
    
    train_df, val_df, test_df = stratified_split(df, 'strat_key', seed=seed)
    
    print(f"Split counts -> Train: {len(train_df)} ({len(train_df)/len(df):.1%}), "
          f"Val: {len(val_df)} ({len(val_df)/len(df):.1%}), "
          f"Test: {len(test_df)} ({len(test_df)/len(df):.1%})")
    
    splits = {
        'train': train_df,
        'val': val_df,
        'test': test_df
    }
    
    summary_stats = {'seed': seed, 'total': len(df)}
    
    for task_name, sys_prompt, label_col in [
        ('polarity', POLARITY_SYSTEM_PROMPT, 'Polarity'),
        ('emotion', EMOTION_SYSTEM_PROMPT, 'Emotions')
    ]:
        summary_stats[task_name] = {}
        for split_name, split_df in splits.items():
            jsonl_filename = os.path.join(output_dir, f"{split_name}_{task_name}.jsonl")
            
            with open(jsonl_filename, 'w', encoding='utf-8') as f:
                for _, row in split_df.iterrows():
                    data = {
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": row['Text']},
                            {"role": "assistant", "content": row[label_col]}
                        ],
                        "metadata": {
                            "chapter": str(row.get('CHAPTER', '')),
                            "character": str(row.get('CHARACTER', '')),
                            "gender": str(row.get('GENDER', ''))
                        }
                    }
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
                    
            label_counts = Counter(split_df[label_col])
            summary_stats[task_name][split_name] = {
                "count": len(split_df),
                "distribution": dict(label_counts)
            }
            print(f"Saved {jsonl_filename} ({len(split_df)} items)")
            
        # Export CSV for test set verification
        csv_filename = os.path.join(output_dir, f"test_{task_name}.csv")
        test_export = test_df[['Text', label_col, 'CHAPTER', 'CHARACTER', 'GENDER']].copy()
        test_export.columns = ['MESSAGE', 'TRUE_LABEL', 'CHAPTER', 'CHARACTER', 'GENDER']
        test_export.to_csv(csv_filename, index=False)
        print(f"Saved test CSV: {csv_filename}")
        
    summary_path = os.path.join(output_dir, "dataset_summary.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, indent=2)
    print(f"Saved dataset summary stats to {summary_path}")
    print("\nDataset preparation completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare unified dataset splits for TLoU experiments.")
    parser.add_argument(
        "--input_excel",
        type=str,
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "Corpus-TLoU-Dialogues", "CorpusDialoguesTLoU.xlsx"),
        help="Path to CorpusDialoguesTLoU.xlsx"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"),
        help="Output directory for generated dataset splits"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split reproducibility")
    
    args = parser.parse_args()
    prepare_splits(args.input_excel, args.output_dir, args.seed)
