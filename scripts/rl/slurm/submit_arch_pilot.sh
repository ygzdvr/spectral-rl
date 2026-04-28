#!/bin/bash
# Submit the 7-mixer arch pilot to SLURM (one job per mixer, parallel on
# distinct GPUs).
#
# Each job runs PPO on Brax ant for 10M env steps with the Brax-matched
# hyperparams + KL early stopping + mamba_version=2 (defaults). Tests PLAN §7
# directional gates at 1 seed.
set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax"
TEMPLATE="$REPO_ROOT/scripts/rl/slurm/train_ppo.sbatch"
RUN_GROUP="slurm-arch-pilot"
TIME="${SLURM_TIME:-1:00:00}"
PARTITION="${SLURM_PARTITION:-ailab}"

cd "$REPO_ROOT"
mkdir -p "runs/$RUN_GROUP" runs/slurm/logs

OVERRIDES=(
    total_env_steps=10000000
    data.env_name=brax_ant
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

for MIXER in attn stu mamba attn_stu attn_mamba stu_mamba attn_stu_mamba; do
    RUN_NAME="$RUN_GROUP-$MIXER"
    sbatch \
        --job-name="$RUN_NAME" \
        --time="$TIME" \
        --partition="$PARTITION" \
        "$TEMPLATE" \
        "configs/rl-ablations/ant-$MIXER.yaml" \
        "${OVERRIDES[@]}" \
        "checkpoint.save_dir=runs/$RUN_GROUP/$MIXER" \
        "run_name=$RUN_NAME"
done

echo
echo "Submitted 7 jobs. Track with: squeue -u \$USER"
