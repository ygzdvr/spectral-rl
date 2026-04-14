#!/bin/bash
# Submit STU sandwich mechanistic probe experiments on della-rse.
# Trains and evaluates stu_sandwich and alt_attn_stu_sandwich across all 11 tasks.
# Final checkpoints are saved (keep_last=2 in configs).
#
# Usage:
#   bash scripts/mechanistic/submit_sandwich_probes.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG_DIR="${REPO_ROOT}/configs/mechanistic"
RUN_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100"
LOG_DIR="${RUN_DIR}/logs"
SLURM_LOG="${LOG_DIR}/slurm_sandwich_probes.out"
TRAIN_SCRIPT="${REPO_ROOT}/scripts/train.py"
EVAL_SCRIPT="${REPO_ROOT}/scripts/mechanistic/eval_accuracy.py"

mkdir -p "${LOG_DIR}"

# 11 tasks x 2 mixers = 22 experiments
# ~5-10 min each -> ~4 hours total, request 6 for safety
sbatch \
    --job-name="mech-sandwich-probes" \
    --account=eladgroup \
    --partition=pli \
    --qos=pli-low \
    --nodes=1 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=4 \
    --mem=32G \
    --time=06:00:00 \
    --output="${SLURM_LOG}" \
    --error="${SLURM_LOG}" \
    --wrap="
set -euo pipefail
cd ${REPO_ROOT}
export PYTHONUNBUFFERED=1
export JAX_TRACEBACK_FILTERING=off

TASKS=(copy induction associative selective_copy needle counting parity state_tracking copy_count state_retrieve selective_parity)
MIXERS=(stu_sandwich alt_attn_stu_sandwich)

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
echo \"All sandwich probe experiments complete.\"
"

echo "Submitted mech-sandwich-probes (22 runs, 6h wall time)"
echo "Monitor: squeue -u $USER --name=mech-sandwich-probes"
echo "Logs: ${SLURM_LOG}"
