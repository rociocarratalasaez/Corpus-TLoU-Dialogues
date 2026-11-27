#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail


MODEL_FAMILIES="${ONE_SHOT_MODEL_FAMILIES:-gemma4 llama3 qwen mistral}"
TASK="${ONE_SHOT_TASK:-both}"
DEVICE="${ONE_SHOT_DEVICE:-auto}"
QUANTIZATION="${ONE_SHOT_QUANTIZATION:-none}"
EXAMPLE_SEED="${ONE_SHOT_EXAMPLE_SEED:-42}"

for model_family in ${MODEL_FAMILIES}; do
    echo "Running one-shot evaluation for ${model_family} (${TASK})"
    python scripts/03_open_models_one_shot.py \
        --model_family "${model_family}" \
        --task "${TASK}" \
        --device "${DEVICE}" \
        --quantization "${QUANTIZATION}" \
        --example_seed "${EXAMPLE_SEED}"
done
