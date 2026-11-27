#!/usr/bin/env bash
#SBATCH --output=logs/gpt_oss_20b_smoke_%j.out
#SBATCH --error=logs/gpt_oss_20b_smoke_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=06:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail

mkdir -p logs results/peft_compatibility

tlou_activate_environment

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

python scripts/08_gpt_oss_smoke.py
