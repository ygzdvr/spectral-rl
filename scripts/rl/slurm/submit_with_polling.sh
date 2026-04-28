#!/bin/bash
# Submit a large batch of SLURM jobs while staying under the per-user QOS cap.
#
# Usage:
#   scripts/rl/slurm/submit_with_polling.sh <joblist-file> [options]
#
# The joblist file has one sbatch invocation per line — everything after
# ``sbatch`` on that line. Example line:
#   --job-name=foo --time=1:00:00 --partition=ailab scripts/rl/slurm/train_ppo.sbatch configs/foo.yaml seed=0
#
# Options (via env vars):
#   MAX_IN_FLIGHT   (default 22)  Max of our pending+running jobs at once.
#   POLL_SECS       (default 30)  Seconds between queue checks.
#   DRY_RUN         (default 0)   Print sbatch commands without submitting.
#   LOG_FILE        (default derived from joblist)  Where to append one line per submission.
#
# The script exits when all jobs are submitted successfully. It does NOT wait
# for the submitted jobs to finish — track with ``squeue -u $USER``.
set -euo pipefail

JOBLIST="${1:?usage: submit_with_polling.sh <joblist-file>}"
if [ ! -f "$JOBLIST" ]; then
    echo "error: joblist file not found: $JOBLIST" >&2
    exit 1
fi

MAX_IN_FLIGHT="${MAX_IN_FLIGHT:-22}"
POLL_SECS="${POLL_SECS:-30}"
DRY_RUN="${DRY_RUN:-0}"
LOG_FILE="${LOG_FILE:-${JOBLIST%.txt}.submit.log}"

# Count non-empty, non-comment lines.
TOTAL=$(grep -cvE '^\s*(#|$)' "$JOBLIST")
echo "joblist:    $JOBLIST ($TOTAL jobs)"
echo "cap:        $MAX_IN_FLIGHT in flight"
echo "poll:      ${POLL_SECS}s"
echo "log:        $LOG_FILE"
[ "$DRY_RUN" = "1" ] && echo "DRY_RUN: submissions will be printed but not executed"
echo

submitted=0
failed=0
: > "$LOG_FILE"

while IFS= read -r line; do
    # Skip blank / comment lines.
    case "$line" in ""|"#"*) continue ;; esac

    # Wait until queue has room.
    while :; do
        inflight=$(squeue -u "$USER" -h 2>/dev/null | wc -l)
        if [ "$inflight" -lt "$MAX_IN_FLIGHT" ]; then
            break
        fi
        printf "\r[%s] queue=%d/%d  submitted=%d/%d  waiting..." \
            "$(date +%H:%M:%S)" "$inflight" "$MAX_IN_FLIGHT" "$submitted" "$TOTAL"
        sleep "$POLL_SECS"
    done

    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry-run] sbatch $line"
        submitted=$((submitted + 1))
        continue
    fi

    # Submit with retry on transient QOS error (in case another user's jobs
    # entered between our probe and our sbatch).
    attempt=0
    succeeded=0
    while :; do
        if output=$(sbatch $line 2>&1); then
            succeeded=1
            break
        fi
        attempt=$((attempt + 1))
        if [ "$attempt" -ge 5 ]; then
            echo
            echo "[$(date +%H:%M:%S)] FAILED after $attempt retries: $line" >&2
            echo "$output" >&2
            echo "FAIL $line -- $output" >> "$LOG_FILE"
            failed=$((failed + 1))
            break
        fi
        sleep "$POLL_SECS"
    done

    if [ "$succeeded" -eq 1 ]; then
        jobid=$(echo "$output" | awk '/Submitted batch job/ {print $4}')
        submitted=$((submitted + 1))
        printf "\r[%s] queue=%d/%d  submitted=%d/%d  jobid=%s %s\n" \
            "$(date +%H:%M:%S)" "$inflight" "$MAX_IN_FLIGHT" "$submitted" "$TOTAL" "$jobid" "${line:0:60}..."
        echo "$jobid $line" >> "$LOG_FILE"
    fi
done < "$JOBLIST"

echo
echo "done: submitted=$submitted  failed=$failed  total=$TOTAL"
echo "track with: squeue -u \$USER"
exit $([ "$failed" -eq 0 ] && echo 0 || echo 1)
