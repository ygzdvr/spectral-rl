#!/usr/bin/env python3
"""Count parameters in an RL ActorCritic from a config YAML.

Useful for per-mixer ``d_model`` hand-tuning to hit the Tier-A (~500K actor +
~500K critic) or Tier-B (~5M each) budgets called out in PLAN §5.3.

Usage:
    # Use default obs/action dims (Ant: 31/8) — fine for Tier sizing:
    uv run --extra rl python scripts/rl/count_params.py configs/rl-ablations/ant-attn.yaml

    # Explicitly supply obs/action dims (avoids importing Brax at all):
    uv run python scripts/rl/count_params.py configs/rl-ablations/ant-attn.yaml \\
        --obs-dim 271 --action-dim 17

    # Probe the configured env for exact dims (requires [rl] extras installed):
    uv run --extra rl python scripts/rl/count_params.py configs/rl-ablations/ant-attn.yaml \\
        --probe-env

    # Verbose: print per-submodule breakdown (actor.torso.blocks[0] etc.).
    uv run --extra rl python scripts/rl/count_params.py configs/rl-ablations/ant-attn.yaml \\
        --verbose
"""
from __future__ import annotations

import argparse

import numpy as np

import jax
from flax import nnx

from stj.rl import ActorCritic, RLTrainConfig


def _count_leaves(state) -> int:
    return sum(int(np.asarray(leaf).size) for leaf in jax.tree.leaves(state))


def _walk(pure: dict | np.ndarray, prefix: str = ""):
    """Yield ``(dotted_path, array)`` pairs from an nnx pure-dict tree."""
    if isinstance(pure, dict):
        for k, v in pure.items():
            sep = "." if prefix else ""
            yield from _walk(v, f"{prefix}{sep}{k}")
    else:
        yield prefix, pure


def _breakdown(model) -> list[tuple[str, int]]:
    """Per-leaf param counts, sorted largest first."""
    pure = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    return sorted(
        ((path, int(np.asarray(leaf).size)) for path, leaf in _walk(pure)),
        key=lambda kv: -kv[1],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Count ActorCritic params.")
    parser.add_argument("config", type=str, help="Path to YAML config.")
    parser.add_argument("--obs-dim", type=int, default=None,
                        help="Override observation dim (default: 31 / Ant).")
    parser.add_argument("--action-dim", type=int, default=None,
                        help="Override action dim (default: 8 / Ant).")
    parser.add_argument("--probe-env", action="store_true",
                        help="Probe obs/action dims from env_bridge.create_env.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-leaf breakdown.")
    parser.add_argument("--target", type=int, default=None,
                        help="Compare total to target (e.g. --target 1000000 for 1M).")
    args, overrides = parser.parse_known_args()

    cfg = RLTrainConfig.load(args.config, overrides=overrides)

    obs_dim = args.obs_dim
    action_dim = args.action_dim

    if args.probe_env:
        from stj.rl.env_bridge import create_env
        env = create_env(cfg.data.env_name, backend=cfg.data.backend)
        if obs_dim is None:
            obs_dim = int(env.observation_size)
        if action_dim is None:
            action_dim = int(env.action_size)

    if obs_dim is None:
        obs_dim = 31
        print("note: --obs-dim not given; defaulting to 31 (Ant).")
    if action_dim is None:
        action_dim = 8
        print("note: --action-dim not given; defaulting to 8 (Ant).")

    ac = ActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        model_cfg=cfg.model,
        history_len=cfg.data.history_len,
        state_dependent_log_std=cfg.ppo.state_dependent_log_std,
        rngs=nnx.Rngs(cfg.seed),
    )

    total = _count_leaves(nnx.state(ac, nnx.Param))
    actor_n = _count_leaves(nnx.state(ac.actor, nnx.Param))
    critic_n = _count_leaves(nnx.state(ac.critic, nnx.Param))

    print(
        f"\nActorCritic params (block={cfg.model.block_type}, "
        f"d_model={cfg.model.d_model}, n_layers={cfg.model.n_layers}, "
        f"n_heads={cfg.model.n_heads}, K={cfg.data.history_len}, "
        f"obs={obs_dim}, action={action_dim}):"
    )
    print(f"  actor  = {actor_n:>10,}  ({actor_n/1e3:>6.1f}K)")
    print(f"  critic = {critic_n:>10,}  ({critic_n/1e3:>6.1f}K)")
    print(f"  TOTAL  = {total:>10,}  ({total/1e3:>6.1f}K / {total/1e6:>5.2f}M)")

    if args.target is not None:
        off = (total - args.target) / args.target * 100.0
        print(f"  target = {args.target:>10,}  ({off:+.1f}%)")

    if args.verbose:
        print("\n-- per-leaf breakdown (largest first) --")
        for path, n in _breakdown(ac):
            print(f"  {n:>10,}  {path}")


if __name__ == "__main__":
    main()
