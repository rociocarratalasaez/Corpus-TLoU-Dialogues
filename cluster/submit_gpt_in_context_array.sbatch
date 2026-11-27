#!/usr/bin/env bash
#SBATCH --job-name=tlou_gpt_icl
#SBATCH --output=logs/gpt_icl_%A_%a.out
#SBATCH --error=logs/gpt_icl_%A_%a.err
#SBATCH --partition=sc-cpu
#SBATCH --account=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-5%3
#SBATCH --export=ALL

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail

mkdir -p logs results/gpt_homogeneous_zero_shot results/gpt_homogeneous_one_shot

tlou_activate_environment
: "${OPENAI_API_KEY:?Export OPENAI_API_KEY before submitting this job}"

models=(gpt-4.1 gpt-4.1 gpt-4.1-mini gpt-4.1-mini gpt-4o-mini gpt-4o-mini)
tasks=(emotion polarity emotion polarity emotion polarity)
model="${models[SLURM_ARRAY_TASK_ID]}"
task="${tasks[SLURM_ARRAY_TASK_ID]}"

python scripts/01_gpt_zero_shot.py \
    --model "${model}" \
    --task "${task}" \
    --shots 0 \
    --output_dir results/gpt_homogeneous_zero_shot

python scripts/01_gpt_one_shot.py \
    --model "${model}" \
    --task "${task}" \
    --example_seed 42 \
    --output_dir results/gpt_homogeneous_one_shot
