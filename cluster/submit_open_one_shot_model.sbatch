#!/usr/bin/env bash
#SBATCH --output=logs/open_one_shot_%x_%j.out
#SBATCH --error=logs/open_one_shot_%x_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH --time=12:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail

mkdir -p logs results/open_models_one_shot

: "${MODEL_FAMILY:?MODEL_FAMILY must be set}"

tlou_activate_environment

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

python scripts/03_open_models_one_shot.py \
    --model_family "${MODEL_FAMILY}" \
    --task both \
    --device auto \
    --quantization none \
    --local_files_only \
    --example_seed 42 \
    --output_dir results/open_models_one_shot
