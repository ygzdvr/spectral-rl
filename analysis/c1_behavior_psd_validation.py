#!/usr/bin/env python3
"""C1 behavior PSD validation.

For each env, the saved spectrum npz has TWO independent frequency-domain
objects:

  1. ``frequencies_hz`` : DMD eigenvalue argument / (2π·dt). One scalar per
     mode. Small in count (rank=64 here), with finite |λ|.
  2. ``psd_freqs`` + ``psd_per_dim`` : Welch power-spectral-density of the
     observation timeseries, averaged across env-segments. Many bins.

If the closed-loop skill spectrum is meaningful, the DMD eigenvalue
frequencies should *line up* with PSD peaks of the observed behavior. This
is a free cross-validation: the DMD eigenvalues are estimated from a
linear fit; the Welch PSD is a non-parametric frequency-domain summary.
Agreement is non-trivial.

We:
  - For each env's trained-policy DMDc spectrum, take the top-K modes by
    ``mode_energy_timeseries`` (excluding |arg|<θ_min drift).
  - Plot the cross-dim PSD (averaged over obs dims) on a log-y axis.
  - Overlay vertical lines at the DMD modes' Hz values.
  - Look for visual / numerical alignment.

Usage:
    python analysis/c1_behavior_psd_validation.py \\
        --spectra data/spectra/humanoid_policy_stoch.npz \\
                  data/spectra/ant_policy_stoch.npz \\
                  data/spectra/ant_push_policy_stoch.npz \\
        --output figures/c1_behavior_psd.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spectra", type=Path, nargs="+", required=True)
    p.add_argument("--top-k", type=int, default=8,
                   help="Number of DMD modes to overlay (top-k by score).")
    p.add_argument("--theta-min", type=float, default=1e-3,
                   help="Reject DMD modes with |arg(λ)| ≤ this rad/step.")
    p.add_argument("--max-magnitude", type=float, default=1.05,
                   help="Reject DMD modes with |λ| > this.")
    p.add_argument("--max-freq-hz", type=float, default=15.0,
                   help="Plot ω axis cap (Hz).")
    p.add_argument("--score", default="persistence",
                   choices=("energy", "persistence", "all"),
                   help="'energy' (= energy×|λ|, picks drift); "
                        "'persistence' (= |λ|^4 × energy, emphasizes "
                        "near-unit-circle modes regardless of amplitude); "
                        "'all' (plot every valid DMD mode).")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dpi", type=int, default=180)
    args = p.parse_args()

    n = len(args.spectra)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.6 * n + 0.5),
                             squeeze=False, sharex=True)
    print(f"\n=== C1 behavior-PSD overlay ===")
    print(f"{'env':>15}  {'#DMD modes':>10}  {'top mode Hz':>12}  "
          f"{'PSD peak Hz':>12}  {'Δ Hz':>8}  {'PSD-peak / DMD-peak':>20}")
    for i, path in enumerate(args.spectra):
        d = np.load(path, allow_pickle=True)
        env_name = str(d["env_name"])
        dt = float(d["dt"])
        eigvals = np.asarray(d["eigenvalues"])
        psd_freqs = np.asarray(d["psd_freqs"])
        psd_per_dim = np.asarray(d["psd_per_dim"])
        # Average PSD across obs dims for one summary curve.
        psd_mean = psd_per_dim.mean(axis=0)

        # Filter DMD eigenvalues + rank by mode_energy_timeseries.
        if "mode_energy_timeseries" in d.files:
            weights = np.asarray(d["mode_energy_timeseries"])
        elif "mode_energy" in d.files:
            weights = np.asarray(d["mode_energy"])
        else:
            weights = np.ones_like(eigvals, dtype=np.float64)
        mags = np.abs(eigvals)
        args_ = np.angle(eigvals)
        valid = (np.abs(args_) > args.theta_min) & (mags <= args.max_magnitude)
        if args.score == "energy":
            score = np.where(valid, np.abs(weights) * mags, -np.inf)
            order = np.argsort(-score)
            chosen = order[:min(args.top_k, int(np.sum(valid)))]
        elif args.score == "persistence":
            # |λ|^4 strongly down-weights modes off the unit circle.
            # Energy multiplied in to break ties between persistent modes
            # of similar |λ|.
            score = np.where(valid, np.abs(weights) * (mags ** 4), -np.inf)
            order = np.argsort(-score)
            chosen = order[:min(args.top_k, int(np.sum(valid)))]
        else:  # "all"
            chosen = np.where(valid)[0]
        chosen_freqs_hz = np.abs(args_[chosen] / (2.0 * np.pi * dt))

        ax = axes[i, 0]
        # Plot averaged PSD (log-y).
        ax.plot(psd_freqs, psd_mean, color="black", lw=1.2,
                label="behavior PSD (mean over obs dims)", zorder=3)
        ax.set_yscale("log")
        # Overlay DMD modes as scatter with size ∝ |λ|^4 × energy and
        # marker height = persistence-weighted score (proxy for visibility
        # along the PSD curve).
        if len(chosen) > 0:
            f_arr = chosen_freqs_hz
            chosen_idx = np.asarray(chosen)
            # |λ|^4 favors near-unit-circle modes; this is the same factor
            # that makes a mode survive in real trajectories.
            size_score = (mags[chosen_idx] ** 4) * np.abs(weights[chosen_idx])
            sz = 12.0 + 200.0 * (size_score / max(size_score.max(), 1e-12))
            # y-anchor: use the PSD value at each DMD freq for visual lineup.
            f_clipped = np.clip(f_arr, psd_freqs.min(), psd_freqs.max())
            y_anchor = np.interp(f_clipped, psd_freqs, psd_mean)
            ax.scatter(f_clipped, y_anchor, s=sz,
                        facecolor="crimson", edgecolor="black", alpha=0.55,
                        linewidth=0.4, label="DMD mode (size ∝ |λ|⁴·energy)",
                        zorder=4)
        ax.set_xlim(0.0, args.max_freq_hz)
        ax.set_xlabel("frequency (Hz)" if i == n - 1 else "")
        ax.set_ylabel(f"{env_name}\nPSD (log)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # Numerical comparison: nearest-PSD-peak to top DMD mode.
        psd_peak_idx = int(np.argmax(psd_mean[psd_freqs <= args.max_freq_hz]))
        psd_peak_hz = float(psd_freqs[psd_peak_idx])
        if len(chosen_freqs_hz) > 0:
            top_dmd = float(chosen_freqs_hz[0])
            delta = top_dmd - psd_peak_hz
            ratio = psd_peak_hz / max(top_dmd, 1e-9)
            top_dmd_str = f"{top_dmd:.4f}"
            delta_str = f"{delta:+.3f}"
            ratio_str = f"{ratio:.3f}"
        else:
            top_dmd_str = delta_str = ratio_str = "—"
        print(f"{env_name:>15}  {len(chosen_freqs_hz):>10}  "
              f"{top_dmd_str:>12}  {psd_peak_hz:>12.4f}  "
              f"{delta_str:>8}  {ratio_str:>20}")

    fig.suptitle("C1 cross-validation: DMD eigenvalue frequencies (red dashed) "
                 "vs behavior Welch PSD (black)",
                 fontsize=11, y=0.995)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
