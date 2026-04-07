#!/bin/bash
# Submit the 5 remaining selective_parity jobs that hit the QOS limit.
# Run this after some earlier jobs complete.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG_DIR="${REPO_ROOT}/configs/mechanistic"
RUN_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100"
LOG_DIR="${RUN_DIR}/logs"
TRAIN_SCRIPT="${REPO_ROOT}/scripts/train.py"
EVAL_SCRIPT="${REPO_ROOT}/scripts/mechanistic/eval_accuracy.py"

TASK="selective_parity"
REMAINING_MIXERS=("stu_mamba" "attn_stu_mamba" "alt_attn_mamba" "alt_stu_mamba" "alt_attn_stu_mamba")

for MIXER in "${REMAINING_MIXERS[@]}"; do
    CONFIG="${CONFIG_DIR}/${TASK}-${MIXER}.yaml"
    JOB_NAME="mech-${TASK}-${MIXER}"
    SLURM_LOG="${LOG_DIR}/slurm_${TASK}_${MIXER}.out"

    sbatch \
        --job-name="${JOB_NAME}" \
        --account=eladgroup \
        --partition=pli \
        --qos=pli-low \
        --nodes=1 \
        --ntasks=1 \
        --gres=gpu:1 \
        --cpus-per-task=4 \
        --mem=32G \
        --time=01:00:00 \
        --output="${SLURM_LOG}" \
        --error="${SLURM_LOG}" \
        --wrap="
set -euo pipefail
cd ${REPO_ROOT}
export PYTHONUNBUFFERED=1
export JAX_TRACEBACK_FILTERING=off

echo '=== Training ${TASK} / ${MIXER} ==='
uv run python ${TRAIN_SCRIPT} ${CONFIG}

echo '=== Evaluating ${TASK} / ${MIXER} ==='
uv run python ${EVAL_SCRIPT} --config ${CONFIG} --task ${TASK} --num-batches 20
"
    echo "Submitted ${JOB_NAME}"
done
