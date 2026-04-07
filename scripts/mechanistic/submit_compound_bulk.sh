#!/bin/bash
# Submit ALL compound mechanistic probe experiments as a single GPU job.
# Runs each task x mixer sequentially within one allocation.
#
# Usage: bash scripts/mechanistic/submit_compound_bulk.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG_DIR="${REPO_ROOT}/configs/mechanistic"
RUN_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100"
LOG_DIR="${RUN_DIR}/logs"
SLURM_LOG="${LOG_DIR}/slurm_compound_bulk.out"
TRAIN_SCRIPT="${REPO_ROOT}/scripts/train.py"
EVAL_SCRIPT="${REPO_ROOT}/scripts/mechanistic/eval_accuracy.py"

mkdir -p "${LOG_DIR}"

# ~20 min per mamba run, ~5 min per others = ~30 jobs * ~8 min avg ≈ 4 hours
# Request 6 hours for safety margin
sbatch \
    --job-name="mech-compound-bulk" \
    --account=eladgroup \
    --partition=pli \
    --qos=pli-low \
    --nodes=1 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=4 \
    --mem=32G \
    --time=08:00:00 \
    --output="${SLURM_LOG}" \
    --error="${SLURM_LOG}" \
    --wrap="
set -euo pipefail
cd ${REPO_ROOT}
export PYTHONUNBUFFERED=1
export JAX_TRACEBACK_FILTERING=off

TASKS=(copy_count state_retrieve selective_parity)
MIXERS=(attn stu mamba attn_stu attn_mamba stu_mamba attn_stu_mamba alt_attn_mamba alt_stu_mamba alt_attn_stu_mamba)

for TASK in \${TASKS[@]}; do
    for MIXER in \${MIXERS[@]}; do
        CONFIG=\"${CONFIG_DIR}/\${TASK}-\${MIXER}.yaml\"
        if [ ! -f \"\${CONFIG}\" ]; then
            echo \"SKIP \${TASK}/\${MIXER} (no config)\"
            continue
        fi
        echo \"\"
        echo \"======================================================\"
        echo \"=== Training \${TASK} / \${MIXER} ===\"
        echo \"======================================================\"
        uv run python ${TRAIN_SCRIPT} \${CONFIG} || { echo \"FAILED training \${TASK}/\${MIXER}\"; continue; }

        echo \"=== Evaluating \${TASK} / \${MIXER} ===\"
        uv run python ${EVAL_SCRIPT} --config \${CONFIG} --task \${TASK} --num-batches 20 || echo \"FAILED eval \${TASK}/\${MIXER}\"
    done
done

echo \"\"
echo \"All compound experiments complete.\"
"

echo "Submitted mech-compound-bulk (30 runs, 6h wall time)"
echo "Monitor: squeue -u \$USER --name=mech-compound-bulk"
echo "Logs: ${SLURM_LOG}"
