#!/usr/bin/env bash
# Fan out the matched-capacity DMD-phase STU ablation: 5 variants × N seeds.
#
# Each job uses the existing scripts/rl/slurm/train_ppo.sbatch driver,
# overriding seed and run_name so checkpoints land in seed-distinct dirs.
#
# Variants (matched at F = H·(1+2q) = 36 filters per layer; H=4, q=4):
#   default-large       — 36 standard Hankel filters, no phase modulation
#   uniform-grid        — 4 Hankel + 32 modulated, phases θ_p = p·π/(q+1)
#   random-phase        — 4 Hankel + 32 modulated, phases ~ U(θ_min, π)
#   dmd-energy          — 4 Hankel + 32 modulated, phases from spectrum
#                         ranked by energy (= dominant skill spectrum)
#   dmd-residual        — 4 Hankel + 32 modulated, phases from spectrum
#                         ranked by energy × radial_residual
#                         (= useful phase-init spectrum)
#
# Banks must be pre-built via scripts/rl/make_dmd_phase_banks.py.

set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax"
NUM_SEEDS="${NUM_SEEDS:-3}"
SEED_START="${SEED_START:-0}"
TIME_LIMIT="${TIME_LIMIT:-1:00:00}"

cd "$REPO_ROOT"

VARIANTS=(default-large uniform-grid random-phase dmd-energy dmd-residual)

submitted=0
for variant in "${VARIANTS[@]}"; do
  cfg="configs/rl-ablations-dmdphase/humanoid-stu-${variant}.yaml"
  if [ ! -f "$cfg" ]; then
    echo "[skip] $cfg not found"
    continue
  fi
  for seed in $(seq "$SEED_START" $((SEED_START + NUM_SEEDS - 1))); do
    job_name="dmdphase-humanoid-${variant}-s${seed}"
    save_dir="./runs/dmdphase/humanoid-stu-${variant}-s${seed}"
    # PPO hyperparameter overrides — match the niche-map config that
    # actually trained humanoid to IQM ~4141 in 10M steps. The defaults in
    # configs/rl-ablations/humanoid-stu.yaml were tuned for a different
    # regime (long rollouts, sparse reward) and yield IQM=0 even at 5M+ steps.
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
echo "Total ${submitted} jobs $([ "${DRY_RUN:-0}" = "0" ] && echo "submitted" || echo "would-submit (DRY_RUN=1)")"
