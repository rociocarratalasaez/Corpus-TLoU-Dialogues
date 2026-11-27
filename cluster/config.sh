#!/usr/bin/env bash
# Shared path settings. Source from a launcher after defining PROJECT_ROOT.
: "${PROJECT_ROOT:?Define PROJECT_ROOT before sourcing cluster/config.sh}"

TLOU_LOCAL_CONFIG="${TLOU_LOCAL_CONFIG:-${PROJECT_ROOT}/cluster/local.env.sh}"
if [[ -f "${TLOU_LOCAL_CONFIG}" ]]; then
    source "${TLOU_LOCAL_CONFIG}" || return 1
fi

export TLOU_CONDA_ROOT="${TLOU_CONDA_ROOT:-${HOME}/miniforge3}"
export TLOU_CONDA_ENV="${TLOU_CONDA_ENV:-llm}"
export TLOU_ACTIVATE_CONDA="${TLOU_ACTIVATE_CONDA:-1}"
export TLOU_CACHE_ROOT="${TLOU_CACHE_ROOT:-${PROJECT_ROOT}/.cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${TLOU_CACHE_ROOT}/huggingface/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${TLOU_CACHE_ROOT}/huggingface/transformers}"
export TORCH_HOME="${TORCH_HOME:-${TLOU_CACHE_ROOT}/torch}"
export TLOU_SCRATCH_BASE="${TLOU_SCRATCH_BASE:-${TMPDIR:-/tmp}}"

# Absolute paths remain valid when a job changes to its snapshot directory.
for tlou_path_name in TLOU_LOCAL_CONFIG TLOU_CONDA_ROOT TLOU_CACHE_ROOT HF_HUB_CACHE TRANSFORMERS_CACHE TORCH_HOME TLOU_SCRATCH_BASE; do
    if [[ "${!tlou_path_name}" != /* ]]; then
        printf 'Use an absolute path for %s\n' "${tlou_path_name}" >&2
        return 1
    fi
done
unset tlou_path_name

case "${TLOU_ACTIVATE_CONDA}" in
    0|1) ;;
    *) printf 'TLOU_ACTIVATE_CONDA must be 0 or 1\n' >&2; return 1 ;;
esac

tlou_activate_environment() {
    if [[ "${TLOU_ACTIVATE_CONDA}" == 0 ]]; then
        return 0
    fi
    if [[ ! -f "${TLOU_CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
        printf 'Conda initialization not found. Set TLOU_CONDA_ROOT, or use TLOU_ACTIVATE_CONDA=0 with an activated environment.\n' >&2
        return 1
    fi
    source "${TLOU_CONDA_ROOT}/etc/profile.d/conda.sh" || return 1
    conda activate "${TLOU_CONDA_ENV}"
}
