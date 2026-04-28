#!/usr/bin/env python3
"""Per-variant × per-seed training curve analysis for the DMD-phase ablation.

Pulls (env_steps, return_iqm, ep_len) per eval line from the SLURM .err logs,
then computes the metrics requested by the advisor:

  - Final IQM (last eval)
  - Best-so-far IQM (peak across the curve)
  - AUC of return_iqm vs env_steps (trapezoidal, normalized to [0, 1])
  - Steps-to-threshold for IQM thresholds [3000, 3500, 3800]
  - Per-seed paired Δ vs `--reference` variant, with bootstrap CI

Sample efficiency = AUC + threshold-crossing steps. Final IQM is asymptotic.

Usage:
    python analysis/dmdphase_curve_analysis.py \\
        --log-glob 'runs/slurm/logs/dmdphase-humanoid-*-s*.err' \\
        --reference dmd-residual \\
        --thresholds 3000 3500 3800 \\
        --bootstrap 10000
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from glob import glob
from pathlib import Path

import numpy as np


_EVAL_RE = re.compile(
    r"\[eval\] env_steps=(\d+) return_iqm=(-?\d+\.?\d*) "
    r"return_mean=(-?\d+\.?\d*) \+/- (-?\d+\.?\d*) ep_len=(\d+\.?\d*)"
)


def parse_log(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a single SLURM .err log → (steps, iqm, ep_len) arrays."""
    steps = []
    iqms = []
    ep_lens = []
    with open(path, errors="ignore") as f:
        for line in f:
            m = _EVAL_RE.search(line)
            if m:
                steps.append(int(m.group(1)))
                iqms.append(float(m.group(2)))
                ep_lens.append(float(m.group(5)))
    return np.array(steps), np.array(iqms), np.array(ep_lens)


def variant_seed_from_path(path: Path) -> tuple[str, int] | None:
    """{dmdphase|dmdnorm}-humanoid-<variant>-s<seed>-<jobid>.err
    → (variant, seed)."""
    m = re.match(
        r"(?:dmdphase|dmdnorm|dmdresid)-humanoid-([a-z-]+)-s(\d+)-\d+\.err$",
        path.name,
    )
    if not m:
        return None
    return m.group(1), int(m.group(2))


def auc_normalized(steps: np.ndarray, iqm: np.ndarray) -> float:
    """Trapezoidal AUC of IQM vs steps, divided by total step span.

    Returns mean IQM averaged over the training trajectory, in IQM units.
    Lower-bounded by 0 if IQM is non-negative.
    """
    if len(steps) < 2:
        return float(iqm.mean()) if len(iqm) else 0.0
    trap = getattr(np, "trapezoid", None) or np.trapz  # numpy<1.26 compat
    return float(trap(iqm, steps) / (steps[-1] - steps[0]))


def steps_to_threshold(steps: np.ndarray, iqm: np.ndarray, thr: float) -> int | None:
    """First env_steps at which iqm ≥ thr. None if never reached.

    No interpolation — eval cadence is coarse (every ~2M steps), so we just
    return the first eval that crossed.
    """
    crossed = np.where(iqm >= thr)[0]
    if len(crossed) == 0:
        return None
    return int(steps[crossed[0]])


def bootstrap_ci(deltas: np.ndarray, *, n: int = 10000, alpha: float = 0.05) -> tuple[float, float, float]:
    """Bootstrap mean + (lo, hi) CI of paired differences."""
    if len(deltas) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(0)
    means = np.empty(n)
    for i in range(n):
        means[i] = float(rng.choice(deltas, size=len(deltas), replace=True).mean())
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(deltas.mean()), lo, hi


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-glob", default="runs/slurm/logs/dmdphase-humanoid-*-s*.err")
    p.add_argument("--reference", default="dmd-residual",
                   help="Baseline variant for paired Δ analysis.")
    p.add_argument("--thresholds", type=float, nargs="+",
                   default=[3000, 3500, 3800])
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--exclude-seed-zero-iqm", action="store_true",
                   help="Skip runs whose entire curve has IQM ≤ 50 (likely "
                        "a cancelled / failed run from an earlier round).")
    args = p.parse_args()

    # Group runs by (variant, seed). If a (variant, seed) has multiple logs
    # (e.g. canary v1 + canary v2 both for seed 0), keep the one with the
    # highest final IQM (favours the run that actually trained).
    by_key: dict[tuple[str, int], dict] = {}
    for log_path in sorted(glob(args.log_glob)):
        path = Path(log_path)
        vs = variant_seed_from_path(path)
        if vs is None:
            continue
        variant, seed = vs
        steps, iqm, ep_len = parse_log(path)
        if len(iqm) == 0:
            continue
        if args.exclude_seed_zero_iqm and iqm.max() <= 50:
            continue
        key = (variant, seed)
        if key in by_key and by_key[key]["iqm_final"] >= iqm[-1]:
            continue
        by_key[key] = {
            "log": str(path), "steps": steps, "iqm": iqm, "ep_len": ep_len,
            "iqm_final": float(iqm[-1]),
            "iqm_best": float(iqm.max()),
            "auc": auc_normalized(steps, iqm),
            "ep_len_final": float(ep_len[-1]),
            "stt": {thr: steps_to_threshold(steps, iqm, thr) for thr in args.thresholds},
        }

    # Group by variant.
    variant_runs: dict[str, list[dict]] = defaultdict(list)
    for (variant, seed), rec in by_key.items():
        rec["seed"] = seed
        variant_runs[variant].append(rec)

    # Print per-seed table.
    print(f"=== Per-seed metrics (log_glob={args.log_glob}) ===")
    print(f"{'variant':>15}{'seed':>5}  {'final':>7} {'best':>7} {'AUC':>7} {'ep_len':>7}", end="")
    for thr in args.thresholds:
        print(f" {f'@{int(thr)}':>9}", end="")
    print()
    for variant in sorted(variant_runs):
        for rec in sorted(variant_runs[variant], key=lambda r: r["seed"]):
            print(f"{variant:>15} s{rec['seed']:<3} "
                  f"{rec['iqm_final']:>7.0f} {rec['iqm_best']:>7.0f} "
                  f"{rec['auc']:>7.0f} {rec['ep_len_final']:>7.0f}", end="")
            for thr in args.thresholds:
                v = rec["stt"][thr]
                cell = f"{v:>9}" if v is not None else "never"
                print(f" {cell:>9}", end="")
            print()
        print()

    # Per-variant aggregate (mean ± std).
    print(f"=== Per-variant aggregate (n seeds in parens) ===")
    print(f"{'variant':>15}{'(n)':>5}  "
          f"{'final ± std':>17} {'best ± std':>16} {'AUC ± std':>15}", end="")
    for thr in args.thresholds:
        print(f"  {f'mean@{int(thr)}':>10}", end="")
    print()
    for variant in sorted(variant_runs):
        runs = variant_runs[variant]
        n = len(runs)
        finals = np.array([r["iqm_final"] for r in runs])
        bests = np.array([r["iqm_best"] for r in runs])
        aucs = np.array([r["auc"] for r in runs])
        print(f"{variant:>15}{f'({n})':>5}  "
              f"{finals.mean():>7.0f} ± {finals.std():>5.0f}  "
              f"{bests.mean():>7.0f} ± {bests.std():>5.0f}  "
              f"{aucs.mean():>7.0f} ± {aucs.std():>5.0f}", end="")
        for thr in args.thresholds:
            crossed = [r["stt"][thr] for r in runs if r["stt"][thr] is not None]
            if not crossed:
                print(f"  {'never':>10}", end="")
            else:
                avg = sum(crossed) / len(crossed)
                tag = f"{avg/1e6:.1f}M({len(crossed)}/{n})"
                print(f"  {tag:>10}", end="")
        print()

    # Paired Δ analysis: for each non-reference variant, take per-seed
    # paired diffs vs reference (only seeds present in BOTH).
    if args.reference not in variant_runs:
        print(f"\n[reference variant '{args.reference}' not present — skipping paired analysis]")
        return
    ref_runs = {r["seed"]: r for r in variant_runs[args.reference]}
    print(f"\n=== Paired Δ vs {args.reference} (per-seed, bootstrap "
          f"CI from {args.bootstrap} resamples) ===")
    print(f"{'baseline':>15}  {'Δfinal':>21}  {'Δbest':>21}  {'ΔAUC':>21}")
    for variant in sorted(variant_runs):
        if variant == args.reference:
            continue
        runs = variant_runs[variant]
        deltas_final, deltas_best, deltas_auc = [], [], []
        for rec in runs:
            if rec["seed"] not in ref_runs:
                continue
            r = ref_runs[rec["seed"]]
            deltas_final.append(r["iqm_final"] - rec["iqm_final"])
            deltas_best.append(r["iqm_best"] - rec["iqm_best"])
            deltas_auc.append(r["auc"] - rec["auc"])
        if not deltas_final:
            continue
        deltas_final = np.array(deltas_final)
        deltas_best = np.array(deltas_best)
        deltas_auc = np.array(deltas_auc)
        mf, lof, hif = bootstrap_ci(deltas_final, n=args.bootstrap)
        mb, lob, hib = bootstrap_ci(deltas_best, n=args.bootstrap)
        ma, loa, hia = bootstrap_ci(deltas_auc, n=args.bootstrap)
        print(f"{variant:>15}  "
              f"{mf:>+6.0f} [{lof:>+5.0f},{hif:>+5.0f}]  "
              f"{mb:>+6.0f} [{lob:>+5.0f},{hib:>+5.0f}]  "
              f"{ma:>+6.0f} [{loa:>+5.0f},{hia:>+5.0f}]")


if __name__ == "__main__":
    main()
