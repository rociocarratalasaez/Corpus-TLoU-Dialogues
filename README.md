# TLoU Models: Code, Configuration, and Data

This package was prepared on November 24, 2026, from the local experiment workspace. It contains code for data preparation, inference, training, and evaluation, along with configurations embedded in the scripts and Slurm launchers. The code has been organized into folders, and input, output, and launch paths have been adjusted accordingly. The data and experimental parameters have been preserved.

The original training, validation, and test splits are included with their reference labels. Model weights, trained adapters, emotion or polarity predictions, computed metrics, result tables, logs, job records, and credentials are not included. Evaluation code is provided so that the experiments can be reproduced. `.gitignore` excludes the usual output directories and file formats.

## Contents

```text
modelos_github/
├── scripts/        # Python code, helper modules, and existing tests
├── cluster/        # Bash launchers and Slurm jobs
├── configs/        # Models, protocols, commands, and dataset hashes
├── data/           # Dataset splits and reference labels
├── environments/   # Dependencies and original environment snapshots
├── examples/       # Minimal execution example
├── docs/           # Experimental configuration and corpus documentation
├── README.md
├── requirements.txt
├── LICENSE
├── NOTICE.md
└── SHA256SUMS
```

Run commands from the package root. Python modules are kept together in `scripts/` to preserve imports and the loading of supporting files.

- `scripts/00_prepare_unified_datasets.py`: prepares the shared dataset splits.
- `scripts/01_gpt_*.py` and `scripts/02_gpt_fine_tuning.py`: GPT-4.1, GPT-4.1-mini, and GPT-4o-mini; zero-shot, one-shot, and fine-tuning workflows.
- `scripts/03_open_models_*.py` and `scripts/04_open_models_fine_tuning.py`: Gemma, Llama 3.1, Qwen, and Mistral families, with additional model identifiers available in the code.
- `scripts/07_llama4_scout_smoke.py`, `scripts/08_llama4_scout_evaluation.py`, `scripts/11_llama4_scout_finetuning_smoke.py`, and `scripts/llama4_quantized_experts.py`: Llama 4 Scout loading, checks, evaluation, and training.
- `scripts/08_gpt_oss_smoke.py`, `scripts/09_gpt_oss_evaluation.py`, `scripts/10_gpt_oss_finetuning.py`, and `scripts/gpt_oss_*.py`: GPT-OSS-20B workflows.
- `scripts/prediction_scoring.py`, `scripts/05_consolidated_evaluation.py`, `scripts/09_rescore_predictions.py`, and `scripts/10_render_harmonized_tables.py`: label parsing and metric/table generation for future runs.
- `scripts/training_batch_audit.py`, `scripts/06_peft_compatibility_smoke.py`, and `scripts/test_*.py`: implementation and training checks.
- `cluster/*.sbatch` and `cluster/*.sh`: launchers and path configuration; experimental resource requests are retained, with optional node selection at submission time.
- `configs/model_inventory.json`: model identifiers present in the code. Inclusion does not imply that experiments were completed for every variant.
- `configs/gemma4_controlled_data.sha256`: hashes of the six original dataset splits.
- `docs/SCORING_POLICY.txt`: scoring rules, without experimental results.
- `SHA256SUMS`: file integrity manifest for this package.

## Environment and Data Setup

`requirements.txt` uses the historical constraints in `environments/cluster-constraints.txt`, extracted from two original `pip freeze` snapshots. See `environments/README.md` for CUDA installation, provenance, and limitations: not all system components were recorded, and no portable version was recorded for `packaging`. Preparing this package did not install dependencies, run training, or make API calls.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The dataset splits are already included and do not need to be regenerated. To prepare them again from the original Excel file, use `python scripts/00_prepare_unified_datasets.py --input_excel /path/to/CorpusDialoguesTLoU.xlsx --output_dir /path/to/new_directory --seed 42`. The Excel file must contain the columns `Text`, `Polarity`, `Emotions`, `CHAPTER`, `CHARACTER`, and `GENDER`. To reproduce the original runs, use the same six splits, containing 1,455 training, 313 validation, and 309 test examples per task. They are included in `data/`, alongside the test reference CSV files and the corpus summary. Verify them from the project root:

```bash
# Linux
sha256sum -c configs/gemma4_controlled_data.sha256
# macOS
shasum -a 256 -c configs/gemma4_controlled_data.sha256
```

A different corpus or preparation procedure may produce different hashes. Do not replace the manifest to bypass the checks used by the controlled experiments.

## Execution Examples

To start with a single task without a GPU, follow the [minimal GPT-4.1-mini polarity example](examples/README.md). It includes a dry run without API calls, a real classification run, and a description of the generated files. The dry run does not require the CUDA environment above.

Run the following commands from the package root after preparing the data and environment:

```bash
# GPT: requires OPENAI_API_KEY in the environment
python scripts/01_gpt_zero_shot.py --model gpt-4.1-mini --task both
python scripts/01_gpt_one_shot.py --model gpt-4.1-mini --task both

# Open-weight models: Llama 3.1 example
python scripts/03_open_models_zero_shot.py --model_family llama3 --task both
python scripts/03_open_models_one_shot.py --model_family llama3 --task both
python scripts/04_open_models_fine_tuning.py --mode train_and_eval --model_family llama3 --task both --n_epochs 3 --batch_size 4 --quantization 4bit --seed 42
```

Base models are retrieved using the identifiers in the code and may require authenticated access. Configure credentials externally. The GPT fine-tuning scripts create jobs through the API; review their options with `--help` before running them.

GPT-OSS and Scout have dedicated loaders and protocols. Refer to their `--help` options, protocol constants, and launchers. GPT-OSS pins revision `6cee5e81ee83917806bbde320786a8fb61efebee`; Scout pins `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3`. Their configurations were designed for V100 GPUs, with training split across four GPUs in a single process. Other model identifiers are not necessarily pinned to a specific base-model commit.

Before using Slurm, configure Conda, model caches, and temporary storage as described in [cluster/README.md](cluster/README.md). Paths are controlled through variables and the Git-ignored local file `cluster/local.env.sh`. Also adapt the partition, account, and resource requests; a specific node can be selected with `sbatch --nodelist=...`. Launchers that enforce offline mode require models to be downloaded beforehand. Create `logs/` before submitting jobs. The full Scout launcher references `validated_23803`: this historical audit is not included. Run a new smoke test and its verification, then update the reference to use that validation. Submit jobs from the project root: `sbatch cluster/launcher_name.sbatch`. Temporary code snapshots created by some jobs retain their internal flat directory structure.

Outputs generated by new runs are outside the scope of this package. No GitHub publication or repository initialization was performed when preparing it.

## Reproducibility and License

- [Per-experiment configuration](docs/EXPERIMENTS.md) and [structured commands](configs/experiments.json).
- [Historical environments and snapshot limitations](environments/README.md).
- [Original data](data/README.md) and [terms of use](docs/DATA_USAGE.md).
- [Attribution and license scope](NOTICE.md): the CC BY-NC-SA 4.0 license declared by the original project is retained. [Full license text](LICENSE).

Predictions and metrics remain excluded. `.gitignore` allows only the selected reference files in `data/`.
