#!/usr/bin/env bash
#SBATCH --job-name=llama4_scout_smoke
#SBATCH --output=logs/llama4_scout_smoke_%j.out
#SBATCH --error=logs/llama4_scout_smoke_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:3
#SBATCH --mem=128G
#SBATCH --time=12:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail

mkdir -p logs results/peft_compatibility

tlou_activate_environment

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export HF_DEACTIVATE_ASYNC_LOAD=1
RUN_DIR="runs/llama4_scout_smoke_${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}"
cp scripts/07_llama4_scout_smoke.py scripts/llama4_quantized_experts.py cluster/submit_llama4_scout_smoke.sbatch "${RUN_DIR}/"
sha256sum "${RUN_DIR}/"*.py "${RUN_DIR}/"*.sbatch
python "${RUN_DIR}/07_llama4_scout_smoke.py" --local_files_only --expected_gpus 3 \
  --output "${RUN_DIR}/llama4_scout_inference_smoke.json"
cp "${RUN_DIR}/llama4_scout_inference_smoke.json" \
  "results/peft_compatibility/llama4_scout_inference_smoke_${SLURM_JOB_ID}.json"
