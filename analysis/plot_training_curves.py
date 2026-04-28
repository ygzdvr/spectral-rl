#!/usr/bin/env python3
"""Plot IQM vs env_steps per mixer from niche-map .err files.

Reads eval lines from SLURM stderr, extracts return_iqm trajectories, plots
one line per seed with mixer-colored traces. Median-across-seeds bold line
optional. Aim: show the mixer-niche signal as a learning curve, not just a
final IQM.

Usage:
    python analysis/plot_training_curves.py \\
        --env humanoid --depth d8 \\
        --output /tmp/curves_humanoid_d8.png
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


EVAL_RE = re.compile(
    r"env_steps=(?P<env_steps>\d+)\s+return_iqm=(?P<iqm>-?[\d.]+)"
)

# Stable mixer order for consistent colors across figures.
MIXER_ORDER = [
    "attn", "stu", "mamba",
    "attn_stu", "attn_mamba", "stu_mamba", "attn_stu_mamba",
]


def parse_err_file(path: Path) -> List[Tuple[int, float]]:
    """Extract (env_steps, iqm) pairs from eval lines in a .err file."""
    out: List[Tuple[int, float]] = []
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return out
    for line in text.splitlines():
        if "[eval]" not in line:
            continue
        m = EVAL_RE.search(line)
        if m:
            out.append((int(m.group("env_steps")), float(m.group("iqm"))))
    return out


def collect_trajectories(
    env: str, mixer: str, depth: str, log_dir: Path,
) -> List[List[Tuple[int, float]]]:
    """One trajectory per seed found on disk."""
    pattern = f"niche-map-{env}-{mixer}-{depth}-s*.err"
    trajs: List[List[Tuple[int, float]]] = []
    for f in sorted(log_dir.glob(pattern)):
        pts = parse_err_file(f)
        if pts:
            trajs.append(pts)
    return trajs


def _plot_one_panel(
    ax, env: str, depth: str, mixers: List[str], log_dir: Path,
    show_seeds: bool, colors: dict,
) -> None:
    for mixer in mixers:
        trajs = collect_trajectories(env, mixer, depth, log_dir)
        if not trajs:
            continue

        max_traj = max(trajs, key=len)
        xs = [x for x, _ in max_traj]

        iqm_matrix = np.full((len(trajs), len(xs)), np.nan)
        for i, traj in enumerate(trajs):
            by_x = dict(traj)
            for j, x in enumerate(xs):
                if x in by_x:
                    iqm_matrix[i, j] = by_x[x]

        if show_seeds:
            for row in iqm_matrix:
                ax.plot(xs, row, color=colors[mixer], alpha=0.2, linewidth=0.8)

        median = np.nanmedian(iqm_matrix, axis=0)
        p25 = np.nanpercentile(iqm_matrix, 25, axis=0)
        p75 = np.nanpercentile(iqm_matrix, 75, axis=0)
        xs_np = np.asarray(xs)
        ax.plot(
            xs_np, median,
            color=colors[mixer], linewidth=2.0,
            label=f"{mixer} (n={len(trajs)})",
        )
        ax.fill_between(
            xs_np, p25, p75, color=colors[mixer], alpha=0.15,
        )

    ax.set_xlabel("env_steps")
    ax.set_ylabel("return IQM")
    ax.set_title(depth)
    ax.grid(alpha=0.3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=str, default="humanoid")
    parser.add_argument(
        "--depths", nargs="+", default=["d4", "d8", "d16"],
        help="One or more depths. Single -> single-panel. Multiple -> side-by-side.",
    )
    parser.add_argument("--mixers", nargs="+", default=MIXER_ORDER)
    parser.add_argument(
        "--log-dir", type=Path, default=Path("runs/slurm/logs"),
    )
    parser.add_argument("--output", type=Path, default=Path("/tmp/curves.png"))
    parser.add_argument(
        "--show-seeds", action="store_true",
        help="Draw individual seed traces (thin) under the median line.",
    )
    parser.add_argument(
        "--shared-ylim", action="store_true",
        help="Use the same y-axis range across all depth panels (for honest comparison).",
    )
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab10")
    colors = {m: cmap(i) for i, m in enumerate(MIXER_ORDER)}

    n = len(args.depths)
    fig, axes = plt.subplots(
        1, n, figsize=(6 * n, 5), squeeze=False, sharey=args.shared_ylim,
    )
    for ax, depth in zip(axes[0], args.depths):
        _plot_one_panel(
            ax, args.env, depth, args.mixers, args.log_dir,
            args.show_seeds, colors,
        )
    # Single legend on the right-most panel.
    axes[0][-1].legend(
        loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, frameon=True,
    )
    fig.suptitle(f"Learning curves — {args.env}", y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
