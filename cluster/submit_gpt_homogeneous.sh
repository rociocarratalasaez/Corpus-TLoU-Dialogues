#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail


if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    read -rsp "OpenAI API key: " OPENAI_API_KEY
    echo
    export OPENAI_API_KEY
fi

: "${OPENAI_API_KEY:?OPENAI_API_KEY is required}"

in_context_job="$(sbatch --parsable cluster/submit_gpt_in_context_array.sbatch)"
fine_tuning_job="$(sbatch --parsable cluster/submit_gpt_finetuning_array.sbatch)"

unset OPENAI_API_KEY

echo "GPT zero-shot/one-shot array: ${in_context_job}"
echo "GPT fine-tuning array: ${fine_tuning_job}"
