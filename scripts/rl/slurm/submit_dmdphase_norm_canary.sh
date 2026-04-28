#!/usr/bin/env bash
# Normalization canary: 6 variants × N seeds.
#
# Variants:
#   default-large           — raw σ-weighted Hankel (Frob ≈ 0.92).
#   default-large-scaled    — same, ×2 scaled (Frob ≈ 1.83) — control for
#                             "is the previous result a scale artifact?"
#   band-uniform            — uniform phases ∈ [0.5, 5] Hz, Frob-matched.
#   band-random             — random phases ∈ [0.5, 5] Hz, Frob-matched.
#   dmd-energy              — DMD energy-ranked phases, Frob-matched.
#   dmd-residual            — DMD energy×residual phases, Frob-matched.
#
# All bank-loaded variants are at the SAME Frobenius norm (≈0.92, matching
# default-large). default-large-scaled is the explicit 2× control to size
# the scale-confound on the unmatched runs.
#
# Submit:
#   bash scripts/rl/slurm/submit_dmdphase_norm_canary.sh
#
# Knobs (env vars):
#   NUM_SEEDS=3 SEED_START=0  (defaults)
#   DRY_RUN=1                 print only
#   TIME_LIMIT=1:00:00

set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax"
NUM_SEEDS="${NUM_SEEDS:-3}"
SEED_START="${SEED_START:-0}"
TIME_LIMIT="${TIME_LIMIT:-1:00:00}"

cd "$REPO_ROOT"

VARIANTS=(default-large default-large-scaled band-uniform band-random dmd-energy dmd-residual)

submitted=0
for variant in "${VARIANTS[@]}"; do
  cfg="configs/rl-ablations-dmdphase-norm/humanoid-stu-${variant}.yaml"
  if [ ! -f "$cfg" ]; then
    echo "[skip] $cfg not found"
    continue
  fi
  for seed in $(seq "$SEED_START" $((SEED_START + NUM_SEEDS - 1))); do
    job_name="dmdnorm-humanoid-${variant}-s${seed}"
    save_dir="./runs/dmdphase-norm/humanoid-stu-${variant}-s${seed}"
    overrides=(
      "seed=${seed}"
      "run_name=${job_name}"
      "checkpoint.save_dir=${save_dir}"
      "wandb.enabled=false"
      # Niche-map PPO hyperparams (the regime that actually trains humanoid).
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
    cmd=(
      sbatch
      --job-name="$job_name"
      --time="$TIME_LIMIT"
      "scripts/rl/slurm/train_ppo.sbatch"
      "$cfg"
      "${overrides[@]}"
    )
    echo "[submit] ${cmd[*]}"
    if [ "${DRY_RUN:-0}" = "0" ]; then
      "${cmd[@]}"
    fi
    submitted=$((submitted + 1))
  done
done

echo
echo "Total ${submitted} jobs $([ "${DRY_RUN:-0}" = "0" ] && echo submitted || echo would-submit)"
