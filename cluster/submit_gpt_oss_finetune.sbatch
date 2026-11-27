#!/usr/bin/env bash
#SBATCH --output=logs/gptoss_ft_%x_%j.out
#SBATCH --error=logs/gptoss_ft_%x_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gpus=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail
: "${TASK:?TASK must be emotion or polarity}"
STAGE="${STAGE:-train}"
tlou_activate_environment
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_DEACTIVATE_ASYNC_LOAD=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN_DIR="${PWD}/runs/${STAGE}_${TASK}_${SLURM_JOB_ID}"
COMMON=(--task "${TASK}" --data_dir "${PROJECT_ROOT}/data"
        --data_manifest "${PWD}/configs/gemma4_controlled_data.sha256" --run_dir "${RUN_DIR}")
python scripts/10_gpt_oss_finetuning.py --stage "${STAGE}" "${COMMON[@]}"
if [[ "${STAGE}" == smoke ]]; then
    python scripts/10_gpt_oss_finetuning.py --stage verify-smoke "${COMMON[@]}"
else
    python scripts/10_gpt_oss_finetuning.py --stage evaluate "${COMMON[@]}"
fi
