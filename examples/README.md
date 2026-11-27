# Minimal Example: GPT-4.1-mini, Polarity, Zero-Shot

This example uses `scripts/01_gpt_zero_shot.py` and the 309 dialogues in `data/test_polarity.jsonl`. Run commands from the root of `modelos_github`.

## Requirements

- A computer with a CPU and Python 3.10 or later. No GPU, CUDA, or local model weights are needed.
- The package files, including the `data/` directory.
- For real inference: the `openai` package, an Internet connection, and `OPENAI_API_KEY` set in the environment with access to `gpt-4.1-mini-2025-04-14`.

## First Run Without API Calls

The `--dry_run` mode uses only the Python standard library. Training dependencies do not need to be installed.

```bash
python3 scripts/01_gpt_zero_shot.py \
  --model gpt-4.1-mini \
  --task polarity \
  --shots 0 \
  --data_dir data \
  --output_dir results/minimal_example_dry_run \
  --dry_run
```

The console ends with `Processed 309/309` and a message indicating that dry-run output was saved without computing accuracy. Two files are generated:

```text
results/minimal_example_dry_run/
├── gpt_gpt-4.1-mini_zero_shot_polarity.csv
└── gpt_gpt-4.1-mini_zero_shot_polarity.csv.metadata.json
```

The CSV contains 309 data rows with `PRED_RAW=DRY_RUN`, `PREDICTION_STATUS=dry_run`, and `IS_DRY_RUN=1`. It contains no real inference results and must not be used to compute metrics. The JSON records the model, configuration, test-file hash, and timing information; its `usage.requests` field counts processed rows even in this mode, rather than actual API calls.

## Running Real Classification

In an activated virtual environment, install only the required SDK, using the versions documented in the package:

```bash
python3 -m pip install -c environments/cluster-constraints.txt openai
```

With `OPENAI_API_KEY` already configured externally, run the same experiment without `--dry_run` and with a different output directory:

```bash
python3 scripts/01_gpt_zero_shot.py \
  --model gpt-4.1-mini \
  --task polarity \
  --shots 0 \
  --data_dir data \
  --output_dir results/minimal_example_real
```

This run sends all 309 test texts to the API, using temperature 0 and a maximum of 20 response tokens per text. It incurs API usage and may retry failed requests. Runtime depends on the service and its limits.

It generates the same two filenames under `results/minimal_example_real/`, now with real responses and `IS_DRY_RUN=0`; the console reports accuracy. Request errors are marked in the CSV, so process completion does not imply that every request succeeded.

Use a new output directory for each repeat run: this script can overwrite existing files. Outputs under `results/` are excluded by `.gitignore` and are not included in the published package. To evaluate emotion, replace `--task polarity` with `--task emotion` and choose another output directory.
