#!/usr/bin/env bash
# Last-chance residualization canary: 5 variants × 3 seeds.
#
# Variants — all at y_RMS matched to default-large (Path B):
#   default-large           — raw σ-weighted Hankel.
#   band-uniform-resid-yrms — band [0.5,5]Hz, GS-residualized + pad, y_RMS.
#   band-random-resid-yrms  — band [0.5,5]Hz, GS-residualized + pad, y_RMS.
#   dmd-energy-resid-yrms   — DMD energy phases, GS-resid + pad, y_RMS.
#   dmd-residual-resid-yrms — DMD energy×residual phases, GS-resid + pad, y_RMS.
#
# Success criterion (advisor's spec):
#   dmd-residual-resid-yrms must beat both band-uniform-resid-yrms AND
#   band-random-resid-yrms on at least one of:
#     final IQM, best-so-far IQM, AUC, high-threshold reliability.

set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax"
NUM_SEEDS="${NUM_SEEDS:-3}"
SEED_START="${SEED_START:-0}"
TIME_LIMIT="${TIME_LIMIT:-1:00:00}"

cd "$REPO_ROOT"

VARIANTS=(default-large band-uniform-resid-yrms band-random-resid-yrms dmd-energy-resid-yrms dmd-residual-resid-yrms)

submitted=0
for variant in "${VARIANTS[@]}"; do
  cfg="configs/rl-ablations-dmdphase-resid-yrms/humanoid-stu-${variant}.yaml"
  if [ ! -f "$cfg" ]; then
    echo "[skip] $cfg not found"
    continue
  fi
  for seed in $(seq "$SEED_START" $((SEED_START + NUM_SEEDS - 1))); do
    job_name="dmdresid-humanoid-${variant}-s${seed}"
    save_dir="./runs/dmdresid/humanoid-stu-${variant}-s${seed}"
    overrides=(
      "seed=${seed}"
      "run_name=${job_name}"
      "checkpoint.save_dir=${save_dir}"
      "wandb.enabled=false"
      "total_env_steps=10000000"
      "data.num_envs=2048"
      "data.env_kwargs.dense_reward=true"
      "ppo.rollout_len=5"
      "ppo.num_minibatches=32"
      "ppo.gamma=0.97"
      "ppo.entropy_coef=0.01"
      "ppo.entropy_coef_end=0.01"
      "ppo.target_kl=0.015"
      "log_every=50"
      "eval.eval_every_env_steps=2000000"
    )
    cmd=(sbatch --job-name="$job_name" --time="$TIME_LIMIT"
         "scripts/rl/slurm/train_ppo.sbatch" "$cfg" "${overrides[@]}")
    echo "[submit] ${cmd[*]}"
    if [ "${DRY_RUN:-0}" = "0" ]; then "${cmd[@]}"; fi
    submitted=$((submitted + 1))
  done
done

echo
echo "Total ${submitted} jobs $([ "${DRY_RUN:-0}" = "0" ] && echo submitted || echo would-submit)"
