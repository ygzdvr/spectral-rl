#!/bin/bash
# Submit ALL mechanistic probe experiments (11 tasks x 13 mixers = 143 runs)
# as a single GPU job on della. Includes the new stu_sandwich and
# alt_attn_stu_sandwich variants alongside all existing mixers.
# Final checkpoints are kept (keep_last=2).
#
# Usage:
#   bash scripts/mechanistic/submit_all_probes.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG_DIR="${REPO_ROOT}/configs/mechanistic"
RUN_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100"
LOG_DIR="${RUN_DIR}/logs"
SLURM_LOG="${LOG_DIR}/slurm_all_probes.out"
TRAIN_SCRIPT="${REPO_ROOT}/scripts/train.py"
EVAL_SCRIPT="${REPO_ROOT}/scripts/mechanistic/eval_accuracy.py"

mkdir -p "${LOG_DIR}"

# 143 experiments x ~5-10 min avg -> ~15-20 hours
# Skip already-completed checkpoints to save time
sbatch \
    --job-name="mech-all-probes" \
    --account=eladgroup \
    --partition=pli \
    --qos=pli-low \
    --nodes=1 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=4 \
    --mem=32G \
    --time=24:00:00 \
    --output="${SLURM_LOG}" \
    --error="${SLURM_LOG}" \
    --wrap="
set -euo pipefail
cd ${REPO_ROOT}
export PYTHONUNBUFFERED=1
export JAX_TRACEBACK_FILTERING=off

TASKS=(copy induction associative selective_copy needle counting parity state_tracking copy_count state_retrieve selective_parity)
MIXERS=(attn stu mamba attn_stu attn_mamba stu_mamba attn_stu_mamba stu_sandwich alt_attn_stu alt_attn_mamba alt_stu_mamba alt_attn_stu_mamba alt_attn_stu_sandwich)

CKPT_BASE=\"${RUN_DIR}/checkpoints\"
COMPLETED=0
SKIPPED=0
FAILED=0

for TASK in \${TASKS[@]}; do
    for MIXER in \${MIXERS[@]}; do
        CONFIG=\"${CONFIG_DIR}/\${TASK}-\${MIXER}.yaml\"
        CKPT_DIR=\"\${CKPT_BASE}/mech-\${TASK}-\${MIXER}\"
        if [ ! -f \"\${CONFIG}\" ]; then
            echo \"SKIP \${TASK}/\${MIXER} (no config)\"
            ((SKIPPED++))
            continue
        fi
        # Skip if checkpoint already exists (already trained)
        if [ -d \"\${CKPT_DIR}\" ] && ls \"\${CKPT_DIR}\"/step_* >/dev/null 2>&1; then
            echo \"SKIP \${TASK}/\${MIXER} (checkpoint exists)\"
            ((SKIPPED++))
            continue
        fi
        echo \"\"
        echo \"======================================================\"
        echo \"=== Training \${TASK} / \${MIXER} ===\"
        echo \"======================================================\"
        uv run python ${TRAIN_SCRIPT} \${CONFIG} || { echo \"FAILED training \${TASK}/\${MIXER}\"; ((FAILED++)); continue; }

        echo \"=== Evaluating \${TASK} / \${MIXER} ===\"
        uv run python ${EVAL_SCRIPT} --config \${CONFIG} --task \${TASK} --num-batches 20 || echo \"FAILED eval \${TASK}/\${MIXER}\"
        ((COMPLETED++))
    done
done

echo \"\"
echo \"All probe experiments complete. Completed=\${COMPLETED} Skipped=\${SKIPPED} Failed=\${FAILED}\"
"

echo "Submitted mech-all-probes (up to 143 runs, 24h wall time)"
echo "Monitor: squeue -u $USER --name=mech-all-probes"
echo "Logs: ${SLURM_LOG}"
