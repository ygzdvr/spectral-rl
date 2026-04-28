#!/bin/bash
#SBATCH --job-name=stj-spectrum
#SBATCH --output=runs/slurm/logs/%x-%j.out
#SBATCH --error=runs/slurm/logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=ailab
#SBATCH --account=ehazan
#SBATCH --qos=gpu-short
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=hd0216@princeton.edu

# ---------------------------------------------------------------------------
# Humanoid spectral validation — runs all three spectra (ρ_random,
# ρ_π_closed-loop, ρ_π+ε_stochastic) sequentially in one job. Output paths
# are deterministic so analysis/dmd_stu_init.py can consume them by name.
#
# Submit with:
#   sbatch scripts/rl/slurm/spectral_validation.sbatch [CKPT_DIR]
#
# CKPT_DIR defaults to runs/niche-map/humanoid-stu-d8-s0/step_00000976.
# ---------------------------------------------------------------------------

set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax"
CKPT_DIR="${1:-runs/niche-map/humanoid-stu-d8-s0/step_00000976}"
NUM_EPISODES="${NUM_EPISODES:-200}"
EPISODE_LENGTH="${EPISODE_LENGTH:-1001}"
NUM_PARALLEL="${NUM_PARALLEL:-32}"
K="${K:-32}"
RANK="${RANK:-64}"
MAX_SNAPSHOTS="${MAX_SNAPSHOTS:-50000}"
ENV="${ENV:-humanoid}"
BACKEND="${BACKEND:-spring}"
SEED="${SEED:-0}"
OUT_DIR="${OUT_DIR:-data/spectra}"

cd "$REPO_ROOT"
mkdir -p runs/slurm/logs "$OUT_DIR"

module --force purge
module load gcc/11
module load cudatoolkit/12.8

source "$REPO_ROOT/activate.sh"

echo "=== job context ==="
echo "job_id:        ${SLURM_JOB_ID:-N/A}"
echo "node:          ${SLURMD_NODENAME:-N/A}"
echo "partition:     ${SLURM_JOB_PARTITION:-N/A}"
echo "ckpt:          $CKPT_DIR"
echo "env:           $ENV (backend=$BACKEND)"
echo "num_episodes:  $NUM_EPISODES x $EPISODE_LENGTH steps (parallel=$NUM_PARALLEL)"
echo "K, rank:       K=$K, rank=$RANK, max_snapshots=$MAX_SNAPSHOTS"
echo "out_dir:       $OUT_DIR"
echo "started:       $(date -Iseconds)"
echo
nvidia-smi
echo

# Common args.
COMMON=(
  --env "$ENV"
  --backend "$BACKEND"
  --num-episodes "$NUM_EPISODES"
  --episode-length "$EPISODE_LENGTH"
  --num-parallel "$NUM_PARALLEL"
  --K "$K"
  --rank "$RANK"
  --max-snapshots "$MAX_SNAPSHOTS"
  --max-snapshots-test 5000
  --holdout-mode episodes
  --holdout-frac 0.1
  --split-streaming
  --seed "$SEED"
)

echo
echo "=========================================================================="
echo "RUN 1/3: ρ_random — uniform-action DMDc spectrum"
echo "=========================================================================="
python -u analysis/env_spectrum.py "${COMMON[@]}" \
  --mode dmdc \
  --action-source random \
  --output "$OUT_DIR/${ENV}_random.npz"

echo
echo "=========================================================================="
echo "RUN 2/3: ρ_π — closed-loop DMD on deterministic policy"
echo "=========================================================================="
python -u analysis/env_spectrum.py "${COMMON[@]}" \
  --mode closed_loop_dmd \
  --action-source policy \
  --policy-checkpoint "$CKPT_DIR" \
  --output "$OUT_DIR/${ENV}_policy_closedloop.npz"

echo
echo "=========================================================================="
echo "RUN 3/3: ρ_π+ε — stochastic-policy DMDc"
echo "=========================================================================="
python -u analysis/env_spectrum.py "${COMMON[@]}" \
  --mode dmdc \
  --action-source policy \
  --stochastic-policy \
  --policy-checkpoint "$CKPT_DIR" \
  --output "$OUT_DIR/${ENV}_policy_stoch.npz"

echo
echo "=========================================================================="
echo "ABLATION: matched-capacity DMD-phase STU vs baselines"
echo "=========================================================================="
ABL_DIR="${OUT_DIR}/ablation"
mkdir -p "$ABL_DIR"
# Run the ablation against each of the three spectra produced above. The
# stochastic-policy DMDc spectrum is the canonical input for the init (it
# captures closed-loop policy-relevant modes without the deterministic-DMDc
# conditioning issues), but we also show the random and closed-loop variants
# so the comparison spans the spectral-decomposition story.
for SPEC in humanoid_random humanoid_policy_closedloop humanoid_policy_stoch; do
  SPEC_PATH="$OUT_DIR/${SPEC}.npz"
  ABL_PATH="$ABL_DIR/${SPEC}_q4.npz"
  echo "  --- ablation: $SPEC ---"
  python -u analysis/dmd_stu_ablation.py \
    --env-spectrum "$SPEC_PATH" \
    --L 256 --H 8 --n-phases 4 \
    --target-source dmd --n-targets 8 \
    --n-random-seeds 16 \
    --output "$ABL_PATH" || echo "    [WARN] ablation failed for $SPEC"
done

echo
echo "finished:  $(date -Iseconds)"
echo "outputs:"
ls -lh "$OUT_DIR/${ENV}_random.npz" \
       "$OUT_DIR/${ENV}_policy_closedloop.npz" \
       "$OUT_DIR/${ENV}_policy_stoch.npz" \
       "$ABL_DIR"/*.npz 2>/dev/null
