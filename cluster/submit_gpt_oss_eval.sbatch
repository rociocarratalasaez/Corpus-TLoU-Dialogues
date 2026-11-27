#!/usr/bin/env bash
#SBATCH --job-name=gptoss20b_eval
#SBATCH --output=logs/gptoss20b_eval_%j.out
#SBATCH --error=logs/gptoss20b_eval_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=24:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail
RUN_DIR="${PWD}/runs/gptoss20b_eval_${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}/data"
cp scripts/gpt_oss_runtime.py scripts/09_gpt_oss_evaluation.py scripts/03_open_models_zero_shot.py \
   scripts/prediction_scoring.py cluster/submit_gpt_oss_eval.sbatch configs/gemma4_controlled_data.sha256 "${RUN_DIR}/"
cp data/{train,val,test}_{emotion,polarity}.jsonl "${RUN_DIR}/data/"
cd "${RUN_DIR}"
sha256sum -c gemma4_controlled_data.sha256
sha256sum ./*.py ./*.sbatch > source.sha256

tlou_activate_environment
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export HF_DEACTIVATE_ASYNC_LOAD=1
export OMP_NUM_THREADS=8

python 09_gpt_oss_evaluation.py --data_dir "${RUN_DIR}/data" \
    --data_manifest "${RUN_DIR}/gemma4_controlled_data.sha256" --run_dir "${RUN_DIR}"
