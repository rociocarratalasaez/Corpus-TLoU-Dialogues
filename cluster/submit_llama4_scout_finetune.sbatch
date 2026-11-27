#!/usr/bin/env bash
#SBATCH --job-name=scout_ft_full
#SBATCH --output=logs/scout_ft_%x_%j.out
#SBATCH --error=logs/scout_ft_%x_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --account=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail
umask 077
TASK="${1:?Specify emotion or polarity}"
case "${TASK}" in emotion|polarity) ;; *) exit 2 ;; esac
LAUNCH_DIR="${SLURM_SUBMIT_DIR}"
SCRATCH_ROOT="${TLOU_SCRATCH_BASE}/${USER}_scout_ft_${TASK}_${SLURM_JOB_ID}"
ARCHIVE="${LAUNCH_DIR}/runs/${SLURM_JOB_ID}"
mkdir -p "${TLOU_SCRATCH_BASE}"
mkdir "${SCRATCH_ROOT}"
mkdir "${SCRATCH_ROOT}/sources" "${SCRATCH_ROOT}/data" "${SCRATCH_ROOT}/tmp"
mkdir -p "${ARCHIVE}"
printf '%s\n' "${SCRATCH_ROOT}" > "${ARCHIVE}/scratch_path.txt"
printf '%s\n' "${TASK}" > "${ARCHIVE}/task.txt"
RUN_DIR="${SCRATCH_ROOT}/run"
persist_audits() {
    for artifact in "${RUN_DIR}/"*_audit.json "${RUN_DIR}/"*.csv "${RUN_DIR}/"*.metadata.json "${RUN_DIR}/"*.raw.jsonl; do
        if [[ -f "${artifact}" ]]; then
            cp "${artifact}" "${ARCHIVE}/" || true
        fi
    done
}
trap persist_audits EXIT
cp "${LAUNCH_DIR}/scripts/"*.py "${LAUNCH_DIR}/configs/gemma4_controlled_data.sha256" "${SCRATCH_ROOT}/sources/"
cp "${LAUNCH_DIR}/data/"*.jsonl "${SCRATCH_ROOT}/data/"
cp -r "${LAUNCH_DIR}/validated_23803" "${SCRATCH_ROOT}/validated_23803"
cd "${SCRATCH_ROOT}/sources"
tlou_activate_environment
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_DEACTIVATE_ASYNC_LOAD=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="${SCRATCH_ROOT}/tmp"
export PYTHONPYCACHEPREFIX="${SCRATCH_ROOT}/pycache"
python -c 'import os, shutil; assert shutil.disk_usage(os.environ["TLOU_SCRATCH_BASE"]).free >= 40 * 1024**3, "Less than 40 GiB free on scratch"'
python test_llama4_scout_finetuning.py
COMMON=(--task "${TASK}" --data_dir "${SCRATCH_ROOT}/data"
        --data_manifest "${PWD}/gemma4_controlled_data.sha256" --run_dir "${RUN_DIR}"
        --reference_smoke_dir "${SCRATCH_ROOT}/validated_23803")
TRAINING_ARGS=()
if [[ -n "${SCOUT_FP16_INITIAL_SCALE:-}" ]]; then
    [[ "${TASK}" == emotion ]] || { printf 'Loss-scale recovery is restricted to emotion\n' >&2; exit 2; }
    TRAINING_ARGS=(--fp16_initial_scale "${SCOUT_FP16_INITIAL_SCALE}")
fi
python 11_llama4_scout_finetuning_smoke.py --stage train "${COMMON[@]}" "${TRAINING_ARGS[@]}"
persist_audits
cp -r "${RUN_DIR}/adapter" "${ARCHIVE}/adapter"
cp "${RUN_DIR}/reload_probe.pt" "${ARCHIVE}/"
python 11_llama4_scout_finetuning_smoke.py --stage evaluate "${COMMON[@]}"
persist_audits
python publish_scout_finetuning.py --run_dir "${ARCHIVE}" --task "${TASK}" \
    --output_dir "${LAUNCH_DIR}/results/open_models_finetuned"
printf 'SCOUT_FULL_FINETUNING_COMPLETE task=%s scratch=%s archive=%s\n' "${TASK}" "${SCRATCH_ROOT}" "${ARCHIVE}"
