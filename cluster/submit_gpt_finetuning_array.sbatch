#!/usr/bin/env bash
#SBATCH --job-name=tlou_gpt_ft
#SBATCH --output=logs/gpt_ft_%A_%a.out
#SBATCH --error=logs/gpt_ft_%A_%a.err
#SBATCH --partition=sc-cpu
#SBATCH --account=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-5%2
#SBATCH --export=ALL

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

set -euo pipefail

mkdir -p logs jobs/gpt_homogeneous results/gpt_homogeneous_finetuned

tlou_activate_environment
: "${OPENAI_API_KEY:?Export OPENAI_API_KEY before submitting this job}"

models=(gpt-4.1 gpt-4.1 gpt-4.1-mini gpt-4.1-mini gpt-4o-mini gpt-4o-mini)
tasks=(emotion polarity emotion polarity emotion polarity)
model="${models[SLURM_ARRAY_TASK_ID]}"
task="${tasks[SLURM_ARRAY_TASK_ID]}"

python scripts/02_gpt_fine_tuning.py \
    --mode create_wait_evaluate \
    --base_model "${model}" \
    --task "${task}" \
    --n_epochs 3 \
    --batch_size 8 \
    --learning_rate_multiplier 2.0 \
    --seed 42 \
    --poll_seconds 60 \
    --timeout_hours 28 \
    --jobs_dir jobs/gpt_homogeneous \
    --output_dir results/gpt_homogeneous_finetuned
