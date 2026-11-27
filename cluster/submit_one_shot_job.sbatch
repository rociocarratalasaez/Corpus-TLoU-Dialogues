#!/usr/bin/env bash
#SBATCH --job-name=tlou_one_shot
#SBATCH --output=logs/one_shot_%j.out
#SBATCH --error=logs/one_shot_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --cpus-per-task=16
#SBATCH --gpus=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail

mkdir -p logs

tlou_activate_environment

export CUDA_VISIBLE_DEVICES="0,1,2,3"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "${HF_HUB_CACHE}" "${TRANSFORMERS_CACHE}" "${TORCH_HOME}"
bash cluster/run_open_models_one_shot.sh
