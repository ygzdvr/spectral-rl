#!/usr/bin/env python3
"""Dump per-env eval returns to diagnose bimodality.

Runs the same ``run_evaluation`` code path as training-time eval but with
a configurable number of envs, prints per-env returns sorted. Resolves
whether the eval IQM of ~4141 reflects actual walking behavior or is the
upper mode of a bimodal stand/fall distribution.

Usage:
    uv run python analysis/debug_eval_distribution.py \\
        configs/rl-ablations/ant-stu.yaml \\
        --resume-from runs/niche-map/humanoid-stu-d8-s0/step_00000976 \\
        --env-name humanoid --num-envs 128
"""
from __future__ import annotations

import argparse
import logging

import jax
import numpy as np

from stj.rl import PPOTrainer, RLTrainConfig
from stj.rl.evaluator import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--resume-from", required=True)
    parser.add_argument("--env-name", default=None)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(format="%(asctime)s %(levelname)-8s| %(message)s", level=logging.INFO)

    overrides = [
        f"checkpoint.resume_from={args.resume_from}",
        "wandb.enabled=false",
        "data.num_envs=1",   # rebuild vs whatever the training num_envs was
        f"eval.num_eval_episodes={args.num_envs}",
    ]
    if args.env_name:
        overrides.append(f"data.env_name={args.env_name}")

    cfg = RLTrainConfig.load(args.config, overrides=overrides)
    trainer = PPOTrainer(cfg)

    # run_evaluation wants a training-wrapped env with num_envs matching
    # num_eval_episodes. We rebuild it here.
    from stj.rl.env_bridge import create_env, wrap_for_training
    raw_env = create_env(cfg.data.env_name, **cfg.data.env_kwargs)
    eval_env = wrap_for_training(
        raw_env,
        episode_length=cfg.data.episode_length,
        action_repeat=cfg.data.action_repeat,
    )

    metrics = run_evaluation(
        trainer.actor_critic,
        eval_env,
        num_eval_episodes=args.num_envs,
        history_len=cfg.data.history_len,
        obs_dim=trainer.obs_dim,
        episode_length=cfg.data.episode_length,
        running_stats=trainer.running_stats,
        key=jax.random.PRNGKey(args.seed),
        normalize_obs=cfg.data.normalize_obs,
        obs_clip=cfg.data.obs_clip,
        action_squash=cfg.ppo.action_squash,
        deterministic=True,
    )

    returns = np.asarray(metrics["eval/returns_per_env"])
    returns_sorted = np.sort(returns)

    print()
    print(f"=== eval distribution on {args.num_envs} envs ===")
    print(f"  IQM:  {float(metrics['eval/return_iqm']):.2f}")
    print(f"  mean: {float(metrics['eval/return_mean']):.2f}")
    print(f"  std:  {float(metrics['eval/return_std']):.2f}")
    print(f"  min:  {float(returns.min()):.2f}")
    print(f"  max:  {float(returns.max()):.2f}")
    print(f"  ep_len: {float(metrics['eval/episode_length']):.1f}")
    print()
    print(f"=== per-env returns (sorted) ===")
    for i, r in enumerate(returns_sorted):
        bar = "█" * int(max(0, r) / 100)
        print(f"  env[{i:3d}] = {r:7.1f}  {bar}")
    print()
    # Bimodality check: histogram bins
    bins = np.linspace(returns.min(), returns.max(), 11)
    hist, edges = np.histogram(returns, bins=bins)
    print(f"=== histogram ===")
    for h, lo, hi in zip(hist, edges[:-1], edges[1:]):
        print(f"  [{lo:7.1f}, {hi:7.1f})  n={h}  {'█' * h}")


if __name__ == "__main__":
    main()
