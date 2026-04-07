#!/bin/bash
# Submit compound mechanistic probe experiments to SLURM.
# Each task x mixer combination runs as a separate job for maximum parallelism.
#
# Usage: bash scripts/mechanistic/submit_compound.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG_DIR="${REPO_ROOT}/configs/mechanistic"
RUN_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100"
LOG_DIR="${RUN_DIR}/logs"
TRAIN_SCRIPT="${REPO_ROOT}/scripts/train.py"
EVAL_SCRIPT="${REPO_ROOT}/scripts/mechanistic/eval_accuracy.py"

mkdir -p "${LOG_DIR}"

COMPOUND_TASKS=("copy_count" "state_retrieve" "selective_parity")
MIXERS=(
    "attn" "stu" "mamba"
    "attn_stu" "attn_mamba" "stu_mamba" "attn_stu_mamba"
    "alt_attn_mamba" "alt_stu_mamba" "alt_attn_stu_mamba"
)

for TASK in "${COMPOUND_TASKS[@]}"; do
    for MIXER in "${MIXERS[@]}"; do
        CONFIG="${CONFIG_DIR}/${TASK}-${MIXER}.yaml"
        if [ ! -f "${CONFIG}" ]; then
            echo "SKIP ${TASK}/${MIXER} (no config)"
            continue
        fi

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
done

echo ""
echo "All compound jobs submitted. Monitor with: squeue -u \$USER --name='mech-*'"
