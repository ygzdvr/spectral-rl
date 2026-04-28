#!/usr/bin/env python3
"""Evaluate a trained PPO policy: load checkpoint -> run eval -> print IQM + CI.

Usage::

    uv run --extra rl python scripts/rl/eval_policy.py \\
        configs/rl-ablations/ant-attn.yaml \\
        --resume-from ./runs/rl-tiera/ant-attn/step_00000076

    # More eval episodes for tighter CI:
    uv run --extra rl python scripts/rl/eval_policy.py <cfg> \\
        --resume-from <ckpt> --num-eval-episodes 256

See PLAN §15 for statistics conventions.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np

from stj.rl import PPOTrainer, RLTrainConfig
from stj.rl.stats import iqm_with_ci, mean_with_ci


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO policy.")
    parser.add_argument("config", type=str, help="Path to YAML config.")
    parser.add_argument(
        "--resume-from", type=str, required=True,
        help="Checkpoint directory (e.g. ./runs/.../step_00000076).",
    )
    parser.add_argument(
        "--num-eval-episodes", type=int, default=None,
        help="Override cfg.eval.num_eval_episodes.",
    )
    parser.add_argument(
        "--bootstraps", type=int, default=2000,
        help="Bootstrap resamples for CI (default 2000).",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="CI significance level (0.05 -> 95%% CI).",
    )
    parser.add_argument(
        "--ci-seed", type=int, default=0,
        help="RNG seed for bootstrap resampling (reproducibility).",
    )
    args, overrides = parser.parse_known_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s| %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    overrides = list(overrides) + [f"checkpoint.resume_from={args.resume_from}"]
    if args.num_eval_episodes is not None:
        overrides.append(f"eval.num_eval_episodes={args.num_eval_episodes}")

    cfg = RLTrainConfig.load(args.config, overrides=overrides)
    trainer = PPOTrainer(cfg)
    metrics = trainer.evaluate()

    # Aggregate scalars always present.
    iqm_scalar = float(metrics["eval/return_iqm"])
    mean_scalar = float(metrics["eval/return_mean"])
    std_scalar = float(metrics["eval/return_std"])
    min_scalar = float(metrics["eval/return_min"])
    max_scalar = float(metrics["eval/return_max"])
    ep_len = float(metrics["eval/episode_length"])

    print()
    print("=" * 62)
    print(f"  PPO evaluation  —  {cfg.data.env_name}  —  {cfg.model.block_type}")
    print("=" * 62)

    # Bootstrap CI when per-episode returns are available.
    per_env = metrics.get("eval/returns_per_env")
    if per_env is not None and np.asarray(per_env).ndim == 1:
        per_env_np = np.asarray(per_env, dtype=np.float64)
        n = per_env_np.size
        iqm_v, iqm_lo, iqm_hi = iqm_with_ci(
            per_env_np,
            n_bootstraps=args.bootstraps,
            alpha=args.alpha,
            seed=args.ci_seed,
        )
        mean_v, mean_lo, mean_hi = mean_with_ci(
            per_env_np,
            n_bootstraps=args.bootstraps,
            alpha=args.alpha,
            seed=args.ci_seed,
        )
        ci_pct = int(round((1.0 - args.alpha) * 100))
        print(
            f"  IQM  return:  {iqm_v:>10.4f}   "
            f"{ci_pct}% CI = [{iqm_lo:>10.4f}, {iqm_hi:>10.4f}]"
        )
        print(
            f"  Mean return:  {mean_v:>10.4f}   "
            f"{ci_pct}% CI = [{mean_lo:>10.4f}, {mean_hi:>10.4f}]"
        )
        print(f"  Episodes:     {n}")
    else:
        # Fall back to scalar-only output.
        print(f"  IQM  return:  {iqm_scalar:>10.4f}")
        print(f"  Mean return:  {mean_scalar:>10.4f}  +/- {std_scalar:.4f}")

    print(f"  Min / Max:    {min_scalar:>10.4f} / {max_scalar:.4f}")
    print(f"  Episode len:  {ep_len:>10.1f}")
    print(f"  From ckpt:    {args.resume_from}")
    print(f"  Env steps:    {int(trainer.loop_state.env_steps):,}")
    print("=" * 62)


if __name__ == "__main__":
    main()
