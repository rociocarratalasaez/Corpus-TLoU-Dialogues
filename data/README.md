# Original Dataset Splits

| Split | Emotion | Polarity |
|---|---:|---:|
| Training | 1455 | 1455 |
| Validation | 313 | 313 |
| Test | 309 | 309 |

Each task represents the same 2,077 dialogues divided into the same splits, with different labels. JSONL files contain `messages` (instruction, text, reference label) and `metadata` (chapter, character, and gender). The two test CSV files provide an auxiliary view with `MESSAGE`, `TRUE_LABEL`, `CHAPTER`, `CHARACTER`, and `GENDER`. `dataset_summary.json` describes the input data; it contains no model results.

Do not train on the test JSONL files: their labels are included exclusively as evaluation references. Verify the files from the project root with `shasum -a 256 -c configs/gemma4_controlled_data.sha256` (macOS) or `sha256sum -c configs/gemma4_controlled_data.sha256` (Linux).

See [data usage](../docs/DATA_USAGE.md), [attribution](../NOTICE.md), and [the license](../LICENSE) for provenance, attribution, and terms of use.
