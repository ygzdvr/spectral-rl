#!/usr/bin/env python3
"""Plot fine-grained PPO training metrics from per-actor_step log lines.

Each actor_step line in a niche-map .err file has the form:
    actor_step=20 env_steps=204800 sps=1547 loss=2.8886 pol=0.0076 val=5.8972 ent=6.7589 kl=0.0766 applied=0.25

log_every=50 → ~20 data points per run (10M env_steps / (50 * 10240 env_steps/step)).
With 5 seeds per (env, mixer, depth), we get ~100 points per cell → much denser than eval (5 points per run).

Default output: 4-panel figure (pol, val, ent, kl) × one env/depth, mixers as colored lines.

Usage:
    python analysis/plot_loss_curves.py --env humanoid --depth d8 \\
        --output /tmp/loss_humanoid_d8.png
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


TRAIN_RE = re.compile(
    r"actor_step=(?P<actor_step>\d+)\s+"
    r"env_steps=(?P<env_steps>\d+)\s+"
    r"sps=(?P<sps>[\d.]+)\s+"
    r"loss=(?P<loss>-?[\d.]+)\s+"
    r"pol=(?P<pol>-?[\d.]+)\s+"
    r"val=(?P<val>-?[\d.]+)\s+"
    r"ent=(?P<ent>-?[\d.]+)\s+"
    r"kl=(?P<kl>-?[\d.]+)\s+"
    # clip / ev were added 2026-04-21; make them optional so wave-1 logs
    # (which have kl followed directly by applied) still parse.
    r"(?:clip=(?P<clip>-?[\d.]+)\s+)?"
    r"(?:ev=(?P<ev>-?[\d.]+)\s+)?"
    r"applied=(?P<applied>[\d.]+)"
)

MIXER_ORDER = [
    "attn", "stu", "mamba",
    "attn_stu", "attn_mamba", "stu_mamba", "attn_stu_mamba",
]

# Which fields to plot and their human labels.
METRICS = [
    ("pol", "policy loss"),
    ("val", "value loss"),
    ("ent", "entropy"),
    ("kl", "KL per epoch"),
    ("clip", "clip fraction"),
    ("ev", "explained variance"),
]


def parse_err_file(path: Path) -> Dict[str, List[Tuple[int, float]]]:
    """Extract per-metric (env_steps, value) lists from a .err file."""
    out: Dict[str, List[Tuple[int, float]]] = {m: [] for m, _ in METRICS}
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return out
    for line in text.splitlines():
        m = TRAIN_RE.search(line)
        if not m:
            continue
        env_steps = int(m.group("env_steps"))
        for key, _ in METRICS:
            val = m.group(key)
            if val is None:
                continue  # optional group missing (e.g. wave-1 logs lack clip/ev)
            out[key].append((env_steps, float(val)))
    return out


def collect_all(
    env: str, mixer: str, depth: str, log_dir: Path,
) -> List[Dict[str, List[Tuple[int, float]]]]:
    pattern = f"niche-map-{env}-{mixer}-{depth}-s*.err"
    return [parse_err_file(f) for f in sorted(log_dir.glob(pattern))]


def _aligned_median(
    trajs: List[List[Tuple[int, float]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stack seeds onto a shared env_steps grid. Returns (xs, median, p25, p75)."""
    if not any(trajs):
        return np.array([]), np.array([]), np.array([]), np.array([])
    longest = max(trajs, key=len)
    xs = [x for x, _ in longest]
    mat = np.full((len(trajs), len(xs)), np.nan)
    for i, traj in enumerate(trajs):
        by_x = dict(traj)
        for j, x in enumerate(xs):
            if x in by_x:
                mat[i, j] = by_x[x]
    return (
        np.asarray(xs),
        np.nanmedian(mat, axis=0),
        np.nanpercentile(mat, 25, axis=0),
        np.nanpercentile(mat, 75, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="humanoid")
    parser.add_argument("--depth", default="d8")
    parser.add_argument("--mixers", nargs="+", default=MIXER_ORDER)
    parser.add_argument("--log-dir", type=Path, default=Path("runs/slurm/logs"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/loss.png"))
    parser.add_argument(
        "--logy", action="store_true",
        help="Use log-scale y-axis for val loss + KL panels.",
    )
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab10")
    colors = {m: cmap(i) for i, m in enumerate(MIXER_ORDER)}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    axes_flat = axes.ravel()

    for mixer in args.mixers:
        per_seed = collect_all(args.env, mixer, args.depth, args.log_dir)
        n = len(per_seed)
        if n == 0:
            continue
        for ax, (key, label) in zip(axes_flat, METRICS):
            trajs = [p[key] for p in per_seed]
            xs, med, p25, p75 = _aligned_median(trajs)
            if xs.size == 0:
                continue
            ax.plot(xs, med, color=colors[mixer], linewidth=1.8,
                    label=f"{mixer} (n={n})" if label == "policy loss" else None)
            ax.fill_between(xs, p25, p75, color=colors[mixer], alpha=0.15)

    for ax, (key, label) in zip(axes_flat, METRICS):
        ax.set_ylabel(label)
        ax.set_xlabel("env_steps")
        ax.grid(alpha=0.3)
        if args.logy and key in ("val", "kl"):
            ax.set_yscale("log")

    axes_flat[0].legend(loc="best", fontsize=8, frameon=True)
    fig.suptitle(f"Training curves — {args.env}, {args.depth}")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
