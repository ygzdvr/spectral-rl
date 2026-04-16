#!/bin/bash
# Monitor pilot runs, extract results, categorize as differentiating/saturated/too-hard
RESULTS_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100/results"
LOG_DIR="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100/logs"

echo "$(date): Checking pilot progress..."

# Check GPU health
for HOST in della-fongpu della-fong della-rse; do
    PROCS=$(ssh $HOST "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null" | wc -l)
    echo "  $HOST: $PROCS GPU processes"
done

# Check log progress
for LOG in pilot_c1 pilot_c2 pilot_c3 pilot_c4 baselines; do
    LAST=$(tail -1 "$LOG_DIR/${LOG}.log" 2>/dev/null)
    EVALS=$(grep -c "=>" "$LOG_DIR/${LOG}.log" 2>/dev/null || echo 0)
    echo "  $LOG: $EVALS tasks evaluated | $LAST"
done

# Extract completed pilot results and categorize
echo ""
echo "=== COMPLETED PILOT RESULTS ==="
for CSV in "$RESULTS_DIR"/param_pilot_c*.csv; do
    [ -f "$CSV" ] || continue
    echo "--- $(basename $CSV) ---"
    # Skip header, print task status spread
    tail -n +2 "$CSV" | while IFS=, read -r task status spread acc_attn acc_stu acc_alt; do
        echo "  $task: $status (spread=$spread) attn=$acc_attn stu=$acc_stu alt=$acc_alt"
    done
done
