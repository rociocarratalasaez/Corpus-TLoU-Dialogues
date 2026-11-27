#!/usr/bin/env bash
#SBATCH --job-name=tlou_open_models
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#SBATCH --partition=sc-gpu
#SBATCH --cpus-per-task=16
#SBATCH --gpus=4
#SBATCH --mem=64G
#SBATCH --time=21:00:00

# Submit with: sbatch cluster/submit_slurm_job.sbatch

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the project root}"
cd "${PROJECT_ROOT}" || exit 1
[[ -d scripts && -d configs ]] || { echo "Run from the organized project root" >&2; exit 1; }
source "${PROJECT_ROOT}/cluster/config.sh" || exit 1

mkdir -p logs
bash cluster/run_cluster_supercom10.sh
