#!/usr/bin/env python3
"""Train a PPO policy on a JaxGCRL env.

Usage:
    uv run python scripts/rl/train_ppo.py configs/rl-ablations/ant-attn.yaml [overrides...]

Overrides follow OmegaConf dotlist syntax, e.g.::

    total_env_steps=20000000 data.num_envs=256 ppo.k_epochs=6

See PLAN.md §5 and §6.1.
"""
from __future__ import annotations

import argparse
import logging

from stj.rl import PPOTrainer, RLTrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PPO policy on a JaxGCRL env.")
    parser.add_argument("config", type=str, help="Path to YAML config file")
    args, overrides = parser.parse_known_args()

    # Surface PPOTrainer.logger.info() calls to stderr with timestamps.
    # ``force=True`` ensures we reset any handler absl/JAX installed during
    # ``from stj.rl import ...`` above — otherwise ``basicConfig`` is a no-op
    # and the root logger stays at the default WARNING level.
    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s| %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    # Orbax emits ~20 INFO lines per checkpoint save; not useful at run scale.
    logging.getLogger("orbax").setLevel(logging.WARNING)
    logging.getLogger("absl").setLevel(logging.WARNING)

    cfg = RLTrainConfig.load(args.config, overrides=overrides)
    trainer = PPOTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
