#!/bin/bash
# Submit all mechanistic probe experiments as SLURM jobs.
# Each job trains one (task, mixer) combination on a single GPU.
#
# Usage:
#   # First generate data (run on login node):
#   uv run python scripts/mechanistic/generate_tasks.py --train-samples 50000 --eval-samples 5000
#
#   # Then submit all jobs:
#   bash scripts/mechanistic/submit_all.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

CONFIG_DIR="configs/mechanistic"
LOG_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs/logs"
mkdir -p "$LOG_DIR"

TASKS=("copy" "induction" "associative" "selective_copy" "needle")
MIXERS=("attn" "stu" "mamba" "attn_stu_mamba")

for task in "${TASKS[@]}"; do
    for mixer in "${MIXERS[@]}"; do
        config="${CONFIG_DIR}/${task}-${mixer}.yaml"
        job_name="mech-${task}-${mixer}"

        if [[ ! -f "$config" ]]; then
            echo "SKIP (no config): $config"
            continue
        fi

        echo "Submitting: $job_name"
        sbatch --job-name="$job_name" \
               --output="${LOG_DIR}/${job_name}_%j.out" \
               --error="${LOG_DIR}/${job_name}_%j.err" \
               --time=00:30:00 \
               --gres=gpu:1 \
               --mem=16G \
               --cpus-per-task=4 \
               --wrap="cd $(pwd) && uv run python scripts/train.py $config"
    done
done

echo ""
echo "Submitted ${#TASKS[@]} x ${#MIXERS[@]} = $(( ${#TASKS[@]} * ${#MIXERS[@]} )) jobs."
echo "Logs in: $LOG_DIR"
echo ""
echo "After training, evaluate accuracy:"
echo "  bash scripts/mechanistic/run_all.sh --eval"
