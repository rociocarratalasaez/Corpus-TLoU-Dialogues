#!/usr/bin/env bash
#SBATCH --output=logs/updated_ft_%x_%j.out
#SBATCH --error=logs/updated_ft_%x_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail

mkdir -p logs checkpoints results/open_models_finetuned

: "${MODEL_FAMILY:?MODEL_FAMILY must be set}"
: "${TASK:?TASK must be set}"
QUANTIZATION="${QUANTIZATION:-4bit}"

tlou_activate_environment

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

python scripts/04_open_models_fine_tuning.py \
    --mode train_and_eval \
    --model_family "${MODEL_FAMILY}" \
    --task "${TASK}" \
    --n_epochs 3 \
    --batch_size 4 \
    --lr 2e-4 \
    --lora_r 16 \
    --lora_alpha 32 \
    --quantization "${QUANTIZATION}" \
    --seed 42 \
    --local_files_only \
    --output_dir results/open_models_finetuned
