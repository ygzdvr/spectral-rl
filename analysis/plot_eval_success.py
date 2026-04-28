#!/usr/bin/env python3
"""Plot eval-time success curves from training .err logs.

Produces a 3-panel figure per run-config:
  1. Success rate (Wang "time at target"):
        fraction of episode time with success==1, averaged across envs.
  2. Time-to-first-target:
        mean first-hit step per env (capped at episode_length).
  3. Hit rate:
        fraction of envs that hit the goal at least once during the episode.

Each panel overlays three curves per threshold (``success`` / ``success_easy``
/ ``success_hard``). Seeds are shown as thin per-seed lines plus a thick
mean-across-seeds line with a shaded [min, max] band.

Requires the log format introduced 2026-04-21 (``eval`` lines now include
env-metric tails such as ``success=0.01 success_time_to_first=140.0
success_hit_rate=0.02``). Older logs parse cleanly but will have empty data.

Usage:
    python analysis/plot_eval_success.py \\
        --log-glob 'runs/slurm/logs/probe-arm_binpick_hard-*.err' \\
        --output /tmp/arm_binpick_hard_eval.png

    # Or point at a single log:
    python analysis/plot_eval_success.py \\
        --logs runs/slurm/logs/probe-arm_binpick_hard-...err

    # Plot only the strict threshold:
    python analysis/plot_eval_success.py --logs ... --thresholds success_hard
"""
from __future__ import annotations

import argparse
import glob
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit(
        "matplotlib not installed. Run: uv pip install matplotlib"
    )


# An [eval] line looks like:
#   2026-04-21 ... INFO | [eval] env_steps=500000 return_iqm=... return_mean=... +/- ... ep_len=...
#   success=0.001 success_easy=0.02 success_hard=0.0
#   success_time_to_first=140.0 success_easy_time_to_first=138.3 success_hard_time_to_first=150.0
#   success_hit_rate=0.002 success_easy_hit_rate=0.04 success_hard_hit_rate=0.0
# (all on one physical line)
EVAL_HEAD_RE = re.compile(r"\[eval\]\s+env_steps=(?P<env_steps>\d+)")
EVAL_KV_RE = re.compile(r"(?P<key>[a-zA-Z_]+)=(?P<val>-?[\d.]+)")

THRESHOLDS = ("success", "success_easy", "success_hard")
# Cosmetic: thresholds in a single stable color per threshold, shared across
# panels so the reader learns the palette once.
THRESH_COLOR = {
    "success": "C0",
    "success_easy": "C1",
    "success_hard": "C3",
}


def _parse_seed(name: str) -> int | None:
    """Extract the ``-s<N>`` seed token from a filename, if present."""
    m = re.search(r"-s(\d+)", name)
    return int(m.group(1)) if m else None


def parse_eval_lines(path: Path) -> Dict[str, List[Tuple[int, float]]]:
    """Return ``{metric_key: [(env_steps, value), ...]}`` for this log."""
    out: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return out
    for line in text.splitlines():
        if "[eval]" not in line:
            continue
        head = EVAL_HEAD_RE.search(line)
        if head is None:
            continue
        env_steps = int(head["env_steps"])
        for kv in EVAL_KV_RE.finditer(line):
            key = kv["key"]
            if key in ("env_steps", "return_mean", "return_std", "return_iqm", "ep_len"):
                continue
            try:
                out[key].append((env_steps, float(kv["val"])))
            except ValueError:
                pass
    return out


def _collect(log_paths: List[Path]) -> Dict[int, Dict[str, List[Tuple[int, float]]]]:
    """Group parsed data by seed (``None`` bucket for logs without a seed token)."""
    by_seed: Dict[int, Dict[str, List[Tuple[int, float]]]] = {}
    for p in log_paths:
        seed = _parse_seed(p.name)
        seed_key = -1 if seed is None else seed
        parsed = parse_eval_lines(p)
        if not parsed:
            continue
        if seed_key in by_seed:
            # Multiple jobids per seed (e.g. a retry); merge.
            for k, v in parsed.items():
                by_seed[seed_key].setdefault(k, []).extend(v)
        else:
            by_seed[seed_key] = dict(parsed)
    return by_seed


def _aligned_matrix(
    per_seed: Dict[int, List[Tuple[int, float]]],
) -> Tuple[List[int], List[List[float]]]:
    """Build x (shared env_steps) and y (per-seed list aligned on x).

    Different seeds may have logged at slightly different actor_steps; we
    take the union of env_steps, sort, and emit a NaN where a seed lacks
    a sample. That lets us plot honest min/max bands without fabricating
    interpolated values.
    """
    all_x: set[int] = set()
    for series in per_seed.values():
        all_x.update(x for x, _ in series)
    x_sorted = sorted(all_x)
    ys: List[List[float]] = []
    for seed, series in per_seed.items():
        lookup = dict(series)
        ys.append([lookup.get(x, float("nan")) for x in x_sorted])
    return x_sorted, ys


def _nanmean_along_seeds(ys: List[List[float]]) -> List[float]:
    import numpy as np

    arr = np.asarray(ys, dtype=float)  # (n_seeds, n_steps)
    with np.errstate(all="ignore"):
        return np.nanmean(arr, axis=0).tolist()


def _nanminmax_along_seeds(ys: List[List[float]]) -> Tuple[List[float], List[float]]:
    import numpy as np

    arr = np.asarray(ys, dtype=float)
    with np.errstate(all="ignore"):
        return np.nanmin(arr, axis=0).tolist(), np.nanmax(arr, axis=0).tolist()


def _plot_panel(ax, by_seed: Dict[int, Dict[str, List[Tuple[int, float]]]],
                key_fn, thresholds: Tuple[str, ...], title: str, ylabel: str,
                ylim: Tuple[float, float] | None = None) -> None:
    """Plot one panel: for each threshold, overlay per-seed + mean across seeds."""
    for thr in thresholds:
        color = THRESH_COLOR.get(thr, None)
        per_seed = {}
        for seed, data in by_seed.items():
            series = data.get(key_fn(thr), [])
            if series:
                per_seed[seed] = sorted(series)
        if not per_seed:
            continue
        x, ys = _aligned_matrix(per_seed)
        # Thin per-seed lines.
        for y in ys:
            ax.plot(x, y, color=color, alpha=0.25, linewidth=0.8)
        # Mean across seeds (thick).
        mean = _nanmean_along_seeds(ys)
        ax.plot(x, mean, color=color, linewidth=2.0, label=thr)
        # Band [min, max] across seeds.
        lo, hi = _nanminmax_along_seeds(ys)
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel("env_steps")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--logs", nargs="+", help="Explicit list of .err files")
    src.add_argument(
        "--log-glob", help="Glob pattern for .err files, e.g. 'runs/slurm/logs/probe-*.err'"
    )
    ap.add_argument(
        "--thresholds",
        nargs="+",
        default=list(THRESHOLDS),
        choices=list(THRESHOLDS),
        help="Which success thresholds to plot",
    )
    ap.add_argument(
        "--scale",
        default="steps",
        choices=("steps", "fraction"),
        help=(
            "Success-rate y-axis. 'steps' = absolute #timesteps at target per "
            "episode (Wang et al. 2025 convention, matches their arm_binpick_hard "
            "0-250 scale). 'fraction' = share of episode timesteps."
        ),
    )
    ap.add_argument("--output", default="/tmp/eval_success.png", help="Output PNG path")
    ap.add_argument("--title", default=None, help="Overall figure title")
    args = ap.parse_args()

    if args.logs:
        log_paths = [Path(p) for p in args.logs]
    else:
        log_paths = [Path(p) for p in sorted(glob.glob(args.log_glob))]

    if not log_paths:
        raise SystemExit(f"No log files matched: {args.log_glob or args.logs}")

    by_seed = _collect(log_paths)
    if not by_seed:
        raise SystemExit(
            "No [eval] env-metric tails found. This script needs logs produced "
            "after 2026-04-21 (eval lines must include `success=...` suffixes). "
            "Wave-1 logs predate the patch and will not work."
        )

    print(f"Parsed {len(log_paths)} log(s) covering seeds: {sorted(by_seed.keys())}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    thresholds = tuple(args.thresholds)

    # Panel 1: success rate (time-at-target).
    if args.scale == "steps":
        _plot_panel(
            axes[0],
            by_seed,
            key_fn=lambda thr: f"{thr}_steps",
            thresholds=thresholds,
            title="Time at target (Wang scale)",
            ylabel="timesteps at goal (integer, per episode)",
        )
    else:
        _plot_panel(
            axes[0],
            by_seed,
            key_fn=lambda thr: thr,
            thresholds=thresholds,
            title="Success rate (time at target, normalized)",
            ylabel="fraction of episode at goal",
            ylim=(0.0, 1.0),
        )
    # Panel 2: time-to-first-target.
    _plot_panel(
        axes[1],
        by_seed,
        key_fn=lambda thr: f"{thr}_time_to_first",
        thresholds=thresholds,
        title="Time to first target",
        ylabel="mean first-hit step (capped at ep_len)",
    )
    # Panel 3: hit rate.
    _plot_panel(
        axes[2],
        by_seed,
        key_fn=lambda thr: f"{thr}_hit_rate",
        thresholds=thresholds,
        title="Hit rate (any-success during episode)",
        ylabel="fraction of envs that ever hit",
        ylim=(0.0, 1.0),
    )

    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=120)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
