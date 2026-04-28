#!/bin/bash
#SBATCH --job-name=stj-ppo
#SBATCH --output=runs/slurm/logs/%x-%j.out
#SBATCH --error=runs/slurm/logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=ailab
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=hd0216@princeton.edu

# ---------------------------------------------------------------------------
# Generic PPO training driver. Submit with:
#
#   sbatch [--job-name=foo] [--time=H:MM:SS] [--partition=...] \
#       scripts/rl/slurm/train_ppo.sbatch \
#       configs/rl-ablations/ant-attn.yaml \
#       total_env_steps=10000000 data.env_name=brax_ant ...
#
# 1st positional arg is the YAML config path; remaining args are passed to
# train_ppo.py as OmegaConf dotlist overrides.
# ---------------------------------------------------------------------------

set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/hd0216/spectral-transformer-jax"
CONFIG="${1:?CONFIG path required as 1st positional arg}"
shift

cd "$REPO_ROOT"
mkdir -p runs/slurm/logs

module --force purge
module load gcc/11
module load cudatoolkit/12.8

# UV cache + venv (also exports VIRTUAL_ENV).
source "$REPO_ROOT/activate.sh"

echo "=== job context ==="
echo "job_id:    ${SLURM_JOB_ID:-N/A}"
echo "job_name:  ${SLURM_JOB_NAME:-N/A}"
echo "node:      ${SLURMD_NODENAME:-N/A}"
echo "partition: ${SLURM_JOB_PARTITION:-N/A}"
echo "time:      ${SLURM_TIMELIMIT:-N/A}"
echo "config:    $CONFIG"
echo "overrides: $*"
echo "started:   $(date -Iseconds)"
echo
nvidia-smi
echo

python -u scripts/rl/train_ppo.py "$CONFIG" "$@"

echo
echo "finished:  $(date -Iseconds)"
