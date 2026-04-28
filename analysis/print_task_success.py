#!/usr/bin/env python3
"""Print task success (and return_iqm) per architecture, aggregated across seeds.

For each (env, mixer, depth) cell in the niche map, parses the training
stderr log and extracts:
  * `env_success` (final value in training-time log lines, i.e. the
    batch-rollout mean across `data.num_envs=2048` envs at the last
    logged actor_step). Only some envs report this (ant_push, arm_grasp
    and a few other target-based envs); pure locomotion envs will show
    "-".
  * `return_iqm` (max over all [eval] lines — the highest IQM return
    the policy achieved at any eval point).

Then aggregates across seeds: max / mean / median / n.

Usage:
    python analysis/print_task_success.py
    python analysis/print_task_success.py --envs ant_push arm_grasp
    python analysis/print_task_success.py --metric success_easy
    python analysis/print_task_success.py --sort-by mean
"""
from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT_LOG_DIR = Path("runs/slurm/logs")

LOG_PATTERN = re.compile(
    r"^niche-map-(?P<env>.+)-"
    r"(?P<mixer>attn_stu_mamba|attn_stu|attn_mamba|stu_mamba|attn|stu|mamba)-"
    r"d(?P<depth>\d+)-s(?P<seed>\d+)-\d+\.err$"
)


def parse_log_name(name: str):
    m = LOG_PATTERN.match(name)
    if m is None:
        return None
    return m["env"], m["mixer"], int(m["depth"]), int(m["seed"])


def scan_log(log_path: Path, metric: str) -> tuple[float | None, float | None]:
    """Single pass through the file: return (final env_{metric}, max return_iqm)."""
    metric_pat = re.compile(rf"env_{re.escape(metric)}=(-?[0-9.]+)")
    iqm_pat = re.compile(r"return_iqm=(-?[0-9.]+)")
    last_metric = None
    best_iqm = None
    try:
        with log_path.open(errors="ignore") as f:
            for line in f:
                m = metric_pat.search(line)
                if m:
                    last_metric = float(m.group(1))
                m = iqm_pat.search(line)
                if m:
                    v = float(m.group(1))
                    if best_iqm is None or v > best_iqm:
                        best_iqm = v
    except FileNotFoundError:
        pass
    return last_metric, best_iqm


def _agg(vals: list[float | None]) -> tuple[float | None, float | None, float | None]:
    xs = [v for v in vals if v is not None]
    if not xs:
        return None, None, None
    return max(xs), statistics.mean(xs), statistics.median(xs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    ap.add_argument("--envs", nargs="*", default=None, help="Restrict to these env names")
    ap.add_argument(
        "--metric",
        default="success",
        choices=["success", "success_easy", "success_hard"],
        help="Which success threshold to aggregate (default: success)",
    )
    ap.add_argument(
        "--sort-by",
        default="mean",
        choices=["max", "mean", "median"],
        help="Sort cells within each env by this aggregate (success first, fallback to iqm)",
    )
    ap.add_argument(
        "--show-missing",
        action="store_true",
        help="Also print cells that have no success metric (locomotion envs)",
    )
    args = ap.parse_args()

    log_dir = Path(args.log_dir)

    # (env, mixer, depth) -> list of (success, best_iqm, seed)
    cells: dict[tuple[str, str, int], list[tuple[float | None, float | None, int]]] = defaultdict(list)

    for log in sorted(log_dir.glob("niche-map-*.err")):
        parsed = parse_log_name(log.name)
        if parsed is None:
            continue
        env, mixer, depth, seed = parsed
        if args.envs and env not in args.envs:
            continue
        succ, iqm = scan_log(log, args.metric)
        cells[(env, mixer, depth)].append((succ, iqm, seed))

    header = (
        f"{'ENV':16s} {'MIXER':18s} {'D':>3s} {'N':>3s} "
        f"{'SUCC(max)':>10s} {'SUCC(mean)':>11s} {'SUCC(med)':>10s} "
        f"{'IQM(max)':>10s} {'IQM(mean)':>10s} {'IQM(med)':>10s}"
    )
    print(header)
    print("-" * len(header))

    def fmt(v: float | None, nd: int = 3) -> str:
        return "   -  " if v is None else f"{v:.{nd}f}"

    rows = []
    for (env, mixer, depth), entries in cells.items():
        n = len(entries)
        succ_max, succ_mean, succ_med = _agg([e[0] for e in entries])
        iqm_max, iqm_mean, iqm_med = _agg([e[1] for e in entries])
        if not args.show_missing and succ_max is None:
            # locomotion env — sort by IQM only
            pass
        rows.append((env, mixer, depth, n, succ_max, succ_mean, succ_med, iqm_max, iqm_mean, iqm_med))

    agg_idx = {"max": 4, "mean": 5, "median": 6}[args.sort_by]
    iqm_agg_idx = agg_idx + 3

    def sort_key(r):
        env, mixer, depth = r[0], r[1], r[2]
        primary = r[agg_idx]
        fallback = r[iqm_agg_idx]
        rank = primary if primary is not None else fallback
        return (env, -(rank if rank is not None else 0), mixer, depth)

    rows.sort(key=sort_key)

    # Print grouped by env with a blank line between groups
    prev_env = None
    for r in rows:
        env = r[0]
        if prev_env is not None and env != prev_env:
            print()
        prev_env = env
        (_env, mixer, depth, n, s_max, s_mean, s_med, i_max, i_mean, i_med) = r
        if not args.show_missing and s_max is None and i_max is None:
            continue
        print(
            f"{env:16s} {mixer:18s} {depth:>3d} {n:>3d} "
            f"{fmt(s_max):>10s} {fmt(s_mean):>11s} {fmt(s_med):>10s} "
            f"{fmt(i_max, 1):>10s} {fmt(i_mean, 1):>10s} {fmt(i_med, 1):>10s}"
        )


if __name__ == "__main__":
    main()
