#!/usr/bin/env bash
# ==============================================================================
# run_cluster_supercom10.sh
# Automated execution script for supercom10 cluster (4x Tesla V100 32GB GPUs)
# Original platform: Rocky Linux 8.10; cache paths are configurable.
# ==============================================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -e # Exit immediately on error
tlou_activate_environment

echo "======================================================================"
echo "Starting Execution on Cluster supercom10"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "======================================================================"

# 0. Check HF connection
echo "===== ENVIRONMENT ====="
which python
python --version

echo "===== HF CLI ====="
hf auth whoami || true

echo "===== TOKEN ====="
python - <<'EOF'
from huggingface_hub.utils import get_token
print("Token:", get_token() is not None)
EOF

echo "===== MODEL TEST ====="
python - <<'EOF'
from transformers import AutoTokenizer

try:
    AutoTokenizer.from_pretrained("google/gemma-4-12B-it")
    print("SUCCESS")
except Exception as e:
    print(type(e).__name__)
    print(e)
EOF

# 1. Cache locations come from cluster/config.sh or the local configuration.
mkdir -p "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME"

export CUDA_VISIBLE_DEVICES="0,1,2,3"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

## mkdir -p "${HF_HOME}" "${TORCH_HOME}"

## echo "[INFO] HF_HOME set to: ${HF_HOME}"
echo "[INFO] HF_HUB_CACHE: $HF_HUB_CACHE"
echo "[INFO] TRANSFORMERS_CACHE: $TRANSFORMERS_CACHE"
echo "[INFO] TORCH_HOME: $TORCH_HOME"

echo "[INFO] Using GPUs: ${CUDA_VISIBLE_DEVICES}"

# Environment activation is performed before the initial checks.

# Post-activation environment checks
echo "===== AFTER CONDA ====="

which python

hf auth whoami || true

python - <<'EOF'
from huggingface_hub import whoami
from huggingface_hub.utils import get_token

print("Token configured:", get_token() is not None)
print("Whoami:", whoami())
EOF

python - <<'EOF'
import huggingface_hub
print(huggingface_hub.__version__)

from huggingface_hub import constants
print(constants.HF_TOKEN_PATH)
EOF






echo "[INFO] Python: $(which python)"
echo "[INFO] Version: $(python --version)"

# 3. Install / Verify Dependencies
echo "[INFO] Verifying & installing dependencies..."
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 || true
python -m pip install -r requirements.txt

# Verify GPU detection
python -c "
import torch
print('CUDA Available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device Count:', torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}:', torch.cuda.get_device_name(i))
"


# 4. Prepare Unified Datasets
echo "----------------------------------------------------------------------"
echo "[STEP 0] Preparing Unified Datasets (70/15/15 split)..."
echo "----------------------------------------------------------------------"
if [ ! -f data/train_polarity.jsonl ]; then
    echo "[INFO] Preparing datasets..."
    python scripts/00_prepare_unified_datasets.py
else
    echo "[INFO] Existing datasets found. Skipping preparation."
fi

# 5. Run Open-Source Models Zero-Shot Evaluation
echo "----------------------------------------------------------------------"
echo "[STEP 1] Open-model zero-shot evaluation (disabled by default)..."
echo "----------------------------------------------------------------------"
# Gemma 4 Zero-Shot
### python scripts/03_open_models_zero_shot.py --model_family gemma4 --model_id google/gemma-4-12B-it --task both --device auto

# Llama 3 Zero-Shot
### python scripts/03_open_models_zero_shot.py --model_family llama3 --model_id meta-llama/Llama-3.1-8B-Instruct --task polarity --device auto --quantization none

# Qwen 3 Zero-Shot
### python scripts/03_open_models_zero_shot.py --model_family qwen --task both --device auto --quantization none

# Mistral Zero-Shot
### python scripts/03_open_models_zero_shot.py --model_family mistral --task both --device auto --quantization none

# 5b. Run Open-Weight Models One-Shot Evaluation
echo "----------------------------------------------------------------------"
echo "[STEP 1b] Open-model one-shot evaluation (${RUN_ONE_SHOT:-disabled})..."
echo "----------------------------------------------------------------------"
if [ "${RUN_ONE_SHOT:-0}" = "1" ]; then
    ONE_SHOT_MODEL_FAMILIES="${ONE_SHOT_MODEL_FAMILIES:-gemma4 llama3 qwen mistral}"
    for model_family in ${ONE_SHOT_MODEL_FAMILIES}; do
        python scripts/03_open_models_one_shot.py \
            --model_family "${model_family}" \
            --task both \
            --device auto \
            --quantization "${ONE_SHOT_QUANTIZATION:-none}" \
            --example_seed "${ONE_SHOT_EXAMPLE_SEED:-42}"
    done
fi

# 6. Run Open-Source Models Fine-Tuning & Evaluation
echo "----------------------------------------------------------------------"
echo "[STEP 2] Running Fine-Tuning (QLoRA) for: ${OPEN_MODEL_FAMILIES:-llama3 qwen mistral}..."
echo "----------------------------------------------------------------------"
# Gemma 4 Fine-Tuning (Polarity & Emotion)
### python scripts/04_open_models_fine_tuning.py --model_family gemma4 --model_id google/gemma-4-12B-it --task both --n_epochs 3 --batch_size 4 --quantization 4bit

OPEN_MODEL_FAMILIES="${OPEN_MODEL_FAMILIES:-llama3 qwen mistral}"
for model_family in ${OPEN_MODEL_FAMILIES}; do
    case "${model_family}" in
        gemma4|llama3|qwen|mistral) ;;
        *)
            echo "[ERROR] Unsupported model family: ${model_family}"
            exit 1
            ;;
    esac

    python scripts/04_open_models_fine_tuning.py \
        --model_family "${model_family}" \
        --task both \
        --n_epochs 3 \
        --batch_size 4 \
        --quantization 4bit
done

# 7. Consolidated Benchmark Evaluation & Summary Tables
echo "----------------------------------------------------------------------"
echo "[STEP 3] Generating Consolidated Summary Tables & Figures..."
echo "----------------------------------------------------------------------"
python scripts/05_consolidated_evaluation.py

echo "======================================================================"
echo "ALL EXPERIMENTS COMPLETED SUCCESSFULLY ON supercom10!"
echo "Consolidated summary tables saved in: ${PROJECT_ROOT}/results/consolidated/"
echo "======================================================================"
