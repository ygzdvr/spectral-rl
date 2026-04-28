#!/bin/bash
# Submit the multi-env mini-pilot: 3 envs × 7 mixers × 3 seeds = 63 jobs.
#
# Tests H1's categorical claim across S (brax_ant, brax_humanoid) and R
# (brax_reacher) primitives. Uses Brax-matched PPO hyperparams + per-epoch
# KL early stopping + mamba_version=2. Each job runs 10M env steps.
set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax"
TEMPLATE="$REPO_ROOT/scripts/rl/slurm/train_ppo.sbatch"
RUN_GROUP="slurm-mini-pilot"
TIME="${SLURM_TIME:-1:00:00}"
PARTITION="${SLURM_PARTITION:-ailab}"

cd "$REPO_ROOT"
mkdir -p "runs/$RUN_GROUP" runs/slurm/logs

ENVS=(brax_ant brax_humanoid brax_reacher)
MIXERS=(attn stu mamba attn_stu attn_mamba stu_mamba attn_stu_mamba)
SEEDS=(0 1 2)

SHARED_OVERRIDES=(
    total_env_steps=10000000
    data.env_kwargs={}
    data.num_envs=2048
    ppo.rollout_len=5
    ppo.num_minibatches=32
    ppo.gamma=0.97
    ppo.entropy_coef=0.01
    ppo.entropy_coef_end=0.01
    ppo.target_kl=0.015
    log_every=50
    eval.eval_every_env_steps=2000000
    wandb.enabled=false
)

submitted=0
for ENV in "${ENVS[@]}"; do
    for MIXER in "${MIXERS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            RUN_NAME="$ENV-$MIXER-s$SEED"
            sbatch \
                --job-name="$RUN_NAME" \
                --time="$TIME" \
                --partition="$PARTITION" \
                "$TEMPLATE" \
                "configs/rl-ablations/ant-$MIXER.yaml" \
                "${SHARED_OVERRIDES[@]}" \
                "data.env_name=$ENV" \
                "seed=$SEED" \
                "checkpoint.save_dir=runs/$RUN_GROUP/$RUN_NAME" \
                "run_name=$RUN_NAME"
            submitted=$((submitted + 1))
        done
    done
done

echo
echo "Submitted $submitted jobs. Track with: squeue -u \$USER"
