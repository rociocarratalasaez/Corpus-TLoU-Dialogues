#!/usr/bin/env bash
#SBATCH --job-name=llama4_scout_eval
#SBATCH --output=logs/llama4_scout_eval_%j.out
#SBATCH --error=logs/llama4_scout_eval_%j.err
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
PROJECT_DIR="$PWD"
RUN_DIR="${PROJECT_DIR}/runs/llama4_scout_eval_${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}/data"
cp scripts/08_llama4_scout_evaluation.py scripts/07_llama4_scout_smoke.py scripts/03_open_models_zero_shot.py \
   scripts/llama4_quantized_experts.py scripts/prediction_scoring.py cluster/submit_llama4_scout_eval.sbatch \
   configs/gemma4_controlled_data.sha256 "${RUN_DIR}/"
cp data/{train,val,test}_{emotion,polarity}.jsonl "${RUN_DIR}/data/"
cp results/peft_compatibility/llama4_scout_inference_smoke_22878.json "${RUN_DIR}/reference_smoke.json"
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

python 08_llama4_scout_evaluation.py \
    --data_dir "${RUN_DIR}/data" \
    --data_manifest "${RUN_DIR}/gemma4_controlled_data.sha256" \
    --run_dir "${RUN_DIR}" \
    --reference_smoke "${RUN_DIR}/reference_smoke.json" \
    --publish_dir "${PROJECT_DIR}/results"
