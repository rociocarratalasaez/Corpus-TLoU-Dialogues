#!/usr/bin/env bash
#SBATCH --job-name=gemma4_controlled_ft
#SBATCH --output=logs/gemma4_controlled_%x_%j.out
#SBATCH --error=logs/gemma4_controlled_%x_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail
TASK="${1:?Pass polarity or emotion}"
case "${TASK}" in polarity|emotion) ;; *) exit 2 ;; esac
RUN_ROOT="${SLURM_SUBMIT_DIR}/runs/gemma4_batch8_20261102/${TASK}_${SLURM_JOB_ID}"
mkdir -p "${RUN_ROOT}"
mkdir "${RUN_ROOT}/checkpoints" "${RUN_ROOT}/results"
tlou_activate_environment
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
printf 'RUN_ROOT=%s\nCUDA_VISIBLE_DEVICES=%s\n' "${RUN_ROOT}" "${CUDA_VISIBLE_DEVICES:-unset}"
scontrol show job "${SLURM_JOB_ID}" > "${RUN_ROOT}/slurm.txt"
cp scripts/04_open_models_fine_tuning.py scripts/training_batch_audit.py scripts/prediction_scoring.py cluster/submit_gemma4_controlled_ft.sbatch configs/gemma4_controlled_data.sha256 "${RUN_ROOT}/"
sha256sum -c configs/gemma4_controlled_data.sha256
sha256sum data/*.jsonl > "${RUN_ROOT}/dataset_sha256.txt"
python -m pip freeze > "${RUN_ROOT}/environment.txt"
python -c 'import torch; assert torch.cuda.device_count() == 1, "Exactly one Slurm-allocated CUDA device required"; print(torch.cuda.get_device_name(0))'
python "${RUN_ROOT}/04_open_models_fine_tuning.py" \
    --mode train --model_family gemma4 --task "${TASK}" \
    --data_dir "${SLURM_SUBMIT_DIR}/data" \
    --checkpoint_dir "${RUN_ROOT}/checkpoints" --output_dir "${RUN_ROOT}/results" \
    --n_epochs 3 --batch_size 4 --lr 2e-4 --lora_r 16 --lora_alpha 32 \
    --quantization 4bit --seed 42 --local_files_only \
    --require_single_gpu --expected_optimizer_steps 546
python "${RUN_ROOT}/04_open_models_fine_tuning.py" \
    --mode evaluate --model_family gemma4 --task "${TASK}" \
    --data_dir "${SLURM_SUBMIT_DIR}/data" \
    --checkpoint_dir "${RUN_ROOT}/checkpoints" --output_dir "${RUN_ROOT}/results" \
    --local_files_only
