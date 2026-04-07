#!/bin/bash
# Run all mechanistic probe experiments.
#
# Usage:
#   bash scripts/mechanistic/run_all.sh          # generate data + configs + train all
#   bash scripts/mechanistic/run_all.sh --eval    # evaluate all completed runs
#
# Each experiment is ~3000 steps on a tiny model (d=64, 3 layers).
# Takes ~2-5 min per experiment on a single GPU.

set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-probes"
RUN_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs"
CONFIG_DIR="configs/mechanistic"
SEQ_LEN=256
MAX_STEPS=3000

TASKS=("copy" "induction" "associative" "selective_copy" "needle")
MIXERS=("attn" "stu" "mamba" "attn_stu_mamba")

# ---------- Generate data + configs ----------
if [[ "${1:-}" != "--eval" ]]; then
    echo "=== Step 1: Generate synthetic data ==="
    uv run python scripts/mechanistic/generate_tasks.py \
        --output-dir "$DATA_DIR" \
        --seq-len "$SEQ_LEN" \
        --train-samples 50000 \
        --eval-samples 5000

    echo ""
    echo "=== Step 2: Generate configs ==="
    uv run python scripts/mechanistic/make_configs.py \
        --data-dir "$DATA_DIR" \
        --run-dir "$RUN_DIR" \
        --seq-len "$SEQ_LEN" \
        --max-steps "$MAX_STEPS"

    echo ""
    echo "=== Step 3: Train ==="
    for task in "${TASKS[@]}"; do
        for mixer in "${MIXERS[@]}"; do
            config="${CONFIG_DIR}/${task}-${mixer}.yaml"
            echo ""
            echo "--- Training: ${task} / ${mixer} ---"
            uv run python scripts/train.py "$config" || echo "FAILED: ${task}-${mixer}"
        done
    done
fi

# ---------- Evaluate accuracy ----------
if [[ "${1:-}" == "--eval" ]] || [[ "${1:-}" != "--eval" ]]; then
    echo ""
    echo "=== Step 4: Evaluate accuracy ==="
    echo ""
    printf "%-20s %-18s %s\n" "TASK" "MIXER" "TOKEN_ACCURACY"
    printf "%-20s %-18s %s\n" "----" "-----" "--------------"

    for task in "${TASKS[@]}"; do
        for mixer in "${MIXERS[@]}"; do
            config="${CONFIG_DIR}/${task}-${mixer}.yaml"
            ckpt_dir="${RUN_DIR}/mech-${task}-${mixer}"

            if [[ -d "$ckpt_dir" ]]; then
                result=$(uv run python scripts/mechanistic/eval_accuracy.py \
                    --config "$config" --task "$task" --num-batches 10 2>&1 | \
                    grep "token_accuracy" | tail -1 | awk '{print $NF}') || result="ERROR"
                printf "%-20s %-18s %s\n" "$task" "$mixer" "$result"
            else
                printf "%-20s %-18s %s\n" "$task" "$mixer" "NO_CHECKPOINT"
            fi
        done
    done
fi
