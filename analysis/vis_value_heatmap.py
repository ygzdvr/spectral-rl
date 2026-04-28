#!/usr/bin/env python3
"""Value function V(s) heatmap over (x, y) for trained PPO policies.

MVP port of Wang et al. 2025 Figure 9 (Q_vis) adapted to our mixer/PPO setting.
Their figure shows the contrastive Q = -||φ(s,a) - ψ(g)||_2 on U4-Maze and
compares depth 4 vs depth 64 for ONE mixer (MLP). Our version shows V(s) from
the PPO critic and compares MIXERS at matched depth — the novel claim is that
different mixer families learn different spatial representations of the same
environment.

Usage (ant, single-mixer MVP):
    uv run --extra rl python analysis/vis_value_heatmap.py \\
        configs/rl-ablations/ant-attn.yaml \\
        --resume-from runs/niche-map/ant-attn-d8-s0/step_00000976 \\
        --output /tmp/v_heatmap_attn_d8.png

Multi-mixer side-by-side (once multiple runs exist):
    uv run --extra rl python analysis/vis_value_heatmap.py \\
        --multi \\
        --ckpts runs/niche-map/ant-attn-d8-s0/step_00000976:attn \\
                runs/niche-map/ant-stu-d8-s0/step_XXXX:stu \\
                runs/niche-map/ant-mamba-d8-s0/step_XXXX:mamba \\
        --config-base configs/rl-ablations/ant-{mixer}.yaml \\
        --output /tmp/v_heatmap_mixers_d8.png

Assumptions / limitations for the MVP:
  * We fabricate the obs by varying (x, y) while holding all other dims at
    their reset mean (a stationary ant at the origin pose). The policy's
    K=32 history is filled with K copies of the same obs — i.e. "static state,
    K=1 effective." Flag this in the caption.
  * The target position is held at the config default (top-right of
    goal_distance radius).
  * No env dynamics: we never step the sim. This visualizes what the critic
    THINKS V would be at a hypothetical (x, y), not a realized trajectory.

For maze envs (simple_u_maze etc.), re-use this same script — the obs layout
is different but the (x, y)-varying pattern generalizes. Add wall overlay via
`--wall-xml`. Deferred until wave 2 produces maze checkpoints.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from stj.rl import PPOTrainer, RLTrainConfig
from stj.rl.normalizer import normalize as normalize_obs


LOGGER = logging.getLogger("vis_value_heatmap")


def _load_trainer(config_path: str, resume_from: str) -> PPOTrainer:
    """Build trainer and restore checkpoint.

    Uses the same code path as eval_policy.py — the trainer ctor auto-restores
    from ``cfg.checkpoint.resume_from`` so we just need the override.
    """
    overrides = [f"checkpoint.resume_from={resume_from}", "wandb.enabled=false"]
    cfg = RLTrainConfig.load(config_path, overrides=overrides)
    trainer = PPOTrainer(cfg)
    return trainer


def _canonical_obs(
    trainer: PPOTrainer,
    *,
    target_pos: Tuple[float, float] | None = None,
) -> np.ndarray:
    """Get a canonical obs by resetting one of the trainer's vmapped envs.

    trainer.env is a batched wrapper; reset takes a per-env rng key array.
    We take env 0's obs as the canonical "neutral ant at origin" state. The
    x,y at indices (0, 1) are near origin (reset noise ≤ 0.1); the grid loop
    overwrites them.

    If ``target_pos`` is provided, overwrite obs[-2:] with this position.
    Used for the target-sweep sanity check: does the mixer's V landscape
    follow the target (= just distance arithmetic) or stay invariant
    (= topology-dependent)?
    """
    keys = jax.random.split(jax.random.PRNGKey(0), trainer.cfg.data.num_envs)
    env_state = trainer.env.reset(keys)
    obs = np.asarray(env_state.obs[0])
    if target_pos is not None:
        obs = obs.copy()
        obs[-2:] = np.asarray(target_pos, dtype=obs.dtype)
    return obs


def _apply_obs_normalization(trainer: PPOTrainer, obs: jax.Array) -> jax.Array:
    """Apply the trainer's running-stats normalization, matching what the
    critic saw during training. Uses the restored stats from the checkpoint.
    """
    return normalize_obs(
        trainer.running_stats, obs, clip=float(trainer.cfg.data.obs_clip),
    )


def _value_grid(
    trainer: PPOTrainer,
    base_obs: np.ndarray,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    n: int,
    x_idx: int = 0,
    y_idx: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate V(s) on an n×n grid over (x, y).

    Returns (xs, ys, V) where V has shape (n, n).
    """
    K = trainer.cfg.data.history_len
    xs = np.linspace(x_range[0], x_range[1], n)
    ys = np.linspace(y_range[0], y_range[1], n)

    # Broadcast base_obs into (n*n, K, obs_dim) with varying (x, y).
    grid_obs = np.tile(base_obs, (n * n, 1))  # (n*n, obs_dim)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    grid_obs[:, x_idx] = XX.ravel()
    grid_obs[:, y_idx] = YY.ravel()
    grid_obs = np.asarray(_apply_obs_normalization(trainer, jnp.asarray(grid_obs)))
    history = np.broadcast_to(grid_obs[:, None, :], (n * n, K, grid_obs.shape[-1])).copy()

    @jax.jit
    def critic_fn(obs_hist: jax.Array) -> jax.Array:
        return trainer.actor_critic.critic(obs_hist, deterministic=True)

    V = np.asarray(critic_fn(jnp.asarray(history))).reshape(n, n)
    return xs, ys, V


def _plot(
    xs: np.ndarray,
    ys: np.ndarray,
    V: np.ndarray,
    *,
    title: str,
    ax=None,
    vmin: float | None = None,
    vmax: float | None = None,
):
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(
        V,
        origin="lower",
        extent=(xs[0], xs[-1], ys[0], ys[-1]),
        cmap="viridis",
        aspect="equal",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return im


def main_single(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    LOGGER.info("loading checkpoint %s ...", args.resume_from)
    trainer = _load_trainer(args.config, args.resume_from)
    obs = _canonical_obs(trainer, target_pos=args.target_pos)
    LOGGER.info("canonical obs shape: %s", obs.shape)

    xs, ys, V = _value_grid(
        trainer,
        base_obs=obs,
        x_range=args.x_range,
        y_range=args.y_range,
        n=args.grid,
        x_idx=args.x_idx,
        y_idx=args.y_idx,
    )
    LOGGER.info("V range: [%.2f, %.2f]", V.min(), V.max())

    fig, ax = plt.subplots(figsize=(6, 6))
    im = _plot(
        xs, ys, V,
        title=f"V(s) — {trainer.cfg.data.env_name} / {trainer.cfg.model.block_type}",
        ax=ax,
    )
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    LOGGER.info("wrote %s", args.output)


def main_multi(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    entries: List[Tuple[str, str]] = []
    for spec in args.ckpts:
        ckpt, name = spec.rsplit(":", 1)
        entries.append((ckpt, name))

    # Two-pass: compute all Vs first, then plot with shared colorbar range.
    # Without this, viridis maps each panel independently and panels with
    # small dynamic range look "more structured" than panels with large range
    # — a pure artifact of per-panel normalization.
    results = []
    for ckpt, name in entries:
        cfg_path = args.config_base.format(mixer=name)
        LOGGER.info("loading %s (%s) ...", name, ckpt)
        trainer = _load_trainer(cfg_path, ckpt)
        obs = _canonical_obs(trainer, target_pos=args.target_pos)
        xs, ys, V = _value_grid(
            trainer, base_obs=obs, x_range=args.x_range, y_range=args.y_range, n=args.grid,
            x_idx=args.x_idx, y_idx=args.y_idx,
        )
        LOGGER.info("  V range for %s: [%.2f, %.2f]", name, V.min(), V.max())
        results.append((name, trainer, xs, ys, V))

    if args.shared_colorbar:
        vmin = min(V.min() for _, _, _, _, V in results)
        vmax = max(V.max() for _, _, _, _, V in results)
        LOGGER.info("shared colorbar: [%.2f, %.2f]", vmin, vmax)
    else:
        vmin = vmax = None

    fig, axes = plt.subplots(
        1, len(entries), figsize=(5 * len(entries), 5), squeeze=False,
    )
    last_im = None
    for (name, trainer, xs, ys, V), ax in zip(results, axes[0]):
        im = _plot(
            xs, ys, V,
            title=f"{name} (d={trainer.cfg.model.n_layers})",
            ax=ax, vmin=vmin, vmax=vmax,
        )
        last_im = im
        if not args.shared_colorbar:
            fig.colorbar(im, ax=ax, shrink=0.8)
    if args.shared_colorbar and last_im is not None:
        fig.colorbar(last_im, ax=axes[0], shrink=0.8, aspect=40, pad=0.02)

    env_name = results[0][1].cfg.data.env_name
    target_str = f" target=({args.target_pos[0]:.1f},{args.target_pos[1]:.1f})" if args.target_pos else ""
    fig.suptitle(f"V(s) across mixers — {env_name}{target_str}")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    LOGGER.info("wrote %s", args.output)


def _parse_range(s: str) -> Tuple[float, float]:
    a, b = s.split(",")
    return float(a), float(b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", help="YAML config (single-mixer mode)")
    parser.add_argument("--resume-from", type=str, help="Checkpoint dir (single-mixer mode)")
    parser.add_argument("--multi", action="store_true", help="Multi-mixer side-by-side mode")
    parser.add_argument(
        "--ckpts", nargs="+",
        help="Multi-mixer: one or more CKPT_PATH:MIXER_NAME entries",
    )
    parser.add_argument(
        "--config-base", type=str, default="configs/rl-ablations/ant-{mixer}.yaml",
        help="Format string for per-mixer config in multi mode.",
    )
    parser.add_argument("--output", type=Path, default=Path("/tmp/v_heatmap.png"))
    parser.add_argument("--grid", type=int, default=50, help="Grid resolution (n×n).")
    parser.add_argument(
        "--x-range", type=_parse_range, default=(-12.0, 12.0),
        help="Comma-separated x_min,x_max (default -12,12 — ant goal_distance=10).",
    )
    parser.add_argument(
        "--y-range", type=_parse_range, default=(-12.0, 12.0),
        help="Comma-separated y_min,y_max.",
    )
    parser.add_argument(
        "--target-pos", type=_parse_range, default=None,
        help="Override target obs[-2:] as x,y (sanity check: does well follow target?).",
    )
    parser.add_argument(
        "--x-idx", type=int, default=0,
        help="Obs index to vary on x-axis (ant uses 0 for body x; arm_reach uses 7 for EEF x).",
    )
    parser.add_argument(
        "--y-idx", type=int, default=1,
        help="Obs index to vary on y-axis (ant uses 1 for body y; arm_reach uses 8 for EEF y).",
    )
    parser.add_argument(
        "--shared-colorbar", action="store_true",
        help="Multi-mode: use global vmin/vmax so panels are directly comparable.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s| %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )

    if args.multi:
        if not args.ckpts:
            parser.error("--multi requires --ckpts")
        main_multi(args)
    else:
        if not args.config or not args.resume_from:
            parser.error("single-mixer mode requires config + --resume-from")
        main_single(args)


if __name__ == "__main__":
    main()
