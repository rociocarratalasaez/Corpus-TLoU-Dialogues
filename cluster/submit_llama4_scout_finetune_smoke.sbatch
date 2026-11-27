#!/usr/bin/env bash
#SBATCH --job-name=scout_ft_smoke
#SBATCH --output=logs/scout_ft_smoke_%j.out
#SBATCH --error=logs/scout_ft_smoke_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail
umask 077
LAUNCH_DIR="${SLURM_SUBMIT_DIR}"
SCRATCH_ROOT="${TLOU_SCRATCH_BASE}/${USER}_scout_ft_smoke_${SLURM_JOB_ID}"
mkdir -p "${TLOU_SCRATCH_BASE}"
mkdir "${SCRATCH_ROOT}"
mkdir "${SCRATCH_ROOT}/sources" "${SCRATCH_ROOT}/data" "${SCRATCH_ROOT}/tmp"
cp "${LAUNCH_DIR}/scripts/"*.py "${LAUNCH_DIR}/configs/gemma4_controlled_data.sha256" "${SCRATCH_ROOT}/sources/"
cp "${LAUNCH_DIR}/data/"*.jsonl "${SCRATCH_ROOT}/data/"
cd "${SCRATCH_ROOT}/sources"
tlou_activate_environment
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_DEACTIVATE_ASYNC_LOAD=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="${SCRATCH_ROOT}/tmp"
export PYTHONPYCACHEPREFIX="${SCRATCH_ROOT}/pycache"
RUN_DIR="${SCRATCH_ROOT}/run"
mkdir -p "${LAUNCH_DIR}/runs/${SLURM_JOB_ID}"
printf '%s\n' "${SCRATCH_ROOT}" > "${LAUNCH_DIR}/runs/${SLURM_JOB_ID}/scratch_path.txt"
persist_audits() {
    for audit in "${RUN_DIR}/"*_audit.json; do
        if [[ -f "${audit}" ]]; then
            cp "${audit}" "${LAUNCH_DIR}/runs/${SLURM_JOB_ID}/" || true
        fi
    done
}
trap persist_audits EXIT
python -c 'import os, shutil; assert shutil.disk_usage(os.environ["TLOU_SCRATCH_BASE"]).free >= 25 * 1024**3, "Less than 25 GiB free on scratch"'
python test_llama4_scout_finetuning.py
COMMON=(--task emotion --data_dir "${SCRATCH_ROOT}/data"
        --data_manifest "${PWD}/gemma4_controlled_data.sha256" --run_dir "${RUN_DIR}")
python 11_llama4_scout_finetuning_smoke.py --stage smoke "${COMMON[@]}"
python 11_llama4_scout_finetuning_smoke.py --stage verify-smoke "${COMMON[@]}"
printf 'SCOUT_QLORA_SMOKE_COMPLETE scratch=%s\n' "${SCRATCH_ROOT}"
