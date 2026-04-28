#!/usr/bin/env python3
"""C1 quantitative package — spectral separation metrics.

Three things, all pure-numpy on saved (|λ|, ω) histograms:

  (a) trained-vs-random separation per env:
        d(ρ_random, ρ_trained)
      using cosine distance and Wasserstein-1 on the (|λ|, ω) grid.

  (b) between-niche separation:
        d(ρ_skill_env_i, ρ_skill_env_j)
      pairwise across {humanoid, ant, ant_push} for each spectrum type.

  (c) "is the skill spectrum non-trivial?" sanity:
        ||ρ_trained − ρ_random||_1  /  total mass
      A near-zero value means trained ≈ random (no skill spectrum).

Inputs are env_spectrum.py outputs in data/spectra/. Outputs a JSON file
plus a printed table.

Usage:
    python analysis/c1_separation_metrics.py \\
        --envs humanoid:data/spectra/humanoid_random.npz:data/spectra/humanoid_policy_stoch.npz \\
              ant:data/spectra/ant_random.npz:data/spectra/ant_policy_stoch.npz \\
              ant_push:data/spectra/ant_push_random.npz:data/spectra/ant_push_policy_stoch.npz \\
        --output data/spectra/c1_separation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_density(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {
        "rho": np.asarray(d["spectral_density_rw"]),
        "r_edges": np.asarray(d["spectral_density_r_edges"]),
        "omega_edges": np.asarray(d["spectral_density_omega_edges"]),
        "mode": str(d["mode"]),
        "action_source": str(d["action_source"]),
        "env_name": str(d["env_name"]),
        "dt": float(d["dt"]),
        "path": str(path),
    }


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.ravel().astype(np.float64)
    b_flat = b.ravel().astype(np.float64)
    na = float(np.linalg.norm(a_flat))
    nb = float(np.linalg.norm(b_flat))
    if na < 1e-12 or nb < 1e-12:
        return 1.0
    return 1.0 - float(np.dot(a_flat, b_flat) / (na * nb))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - cosine_distance(a, b)


def l1_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.abs(a - b)))


def wasserstein_1d_signed_1d(rho_a: np.ndarray, rho_b: np.ndarray,
                              edges: np.ndarray) -> float:
    """1-D Wasserstein-1 between two histograms over the same bin edges.

    EMD = Σ |CDF_a(x) - CDF_b(x)| · Δx, integrated over the bin spacing.
    Both inputs must be normalized (sum=1) for a valid Wasserstein.
    """
    a = rho_a.astype(np.float64).ravel()
    b = rho_b.astype(np.float64).ravel()
    if abs(a.sum() - 1.0) > 1e-3 or abs(b.sum() - 1.0) > 1e-3:
        a = a / max(a.sum(), 1e-12)
        b = b / max(b.sum(), 1e-12)
    bin_widths = np.diff(edges)
    cdf_a = np.cumsum(a)
    cdf_b = np.cumsum(b)
    # Trapezoidal integration of |CDF_a - CDF_b| × bin_width.
    return float(np.sum(np.abs(cdf_a - cdf_b)[:-1] * bin_widths[:-1]))


def wasserstein_2d_marginal_avg(rho_a: np.ndarray, rho_b: np.ndarray,
                                 r_edges: np.ndarray, omega_edges: np.ndarray) -> float:
    """Approximate 2D Wasserstein by averaging the |λ| and ω marginals.

    Not the true 2D EMD, but cheap and monotone in spectral dissimilarity.
    """
    a_lam = rho_a.sum(axis=1)
    b_lam = rho_b.sum(axis=1)
    a_om = rho_a.sum(axis=0)
    b_om = rho_b.sum(axis=0)
    w_lam = wasserstein_1d_signed_1d(a_lam, b_lam, r_edges)
    w_om = wasserstein_1d_signed_1d(a_om, b_om, omega_edges)
    return 0.5 * (w_lam + w_om)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--envs", nargs="+", required=True,
                   help="<label>:<random_npz>:<trained_npz> per env")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    envs: dict[str, dict] = {}
    for spec in args.envs:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError(f"Bad --envs entry {spec!r}; expected label:random:trained")
        label, rand_path, trained_path = parts
        rand = load_density(Path(rand_path))
        trained = load_density(Path(trained_path))
        if rand["env_name"] != trained["env_name"]:
            raise ValueError(f"env_name mismatch in {label}")
        # Validate shape consistency.
        if rand["rho"].shape != trained["rho"].shape:
            raise ValueError(f"shape mismatch in {label}")
        skill = trained["rho"] - rand["rho"]
        envs[label] = {
            "random": rand, "trained": trained, "skill": skill,
        }

    # (a) trained-vs-random separation per env.
    print(f"\n=== (a) Trained-vs-random separation per env ===")
    print(f"{'env':>15}  {'1-cos(rand,trn)':>17}  {'L1(rand-trn)':>14}  "
          f"{'W1_avg':>10}  {'||skill||_1':>12}")
    sep_results = {}
    for label, x in envs.items():
        rand = x["random"]["rho"]
        trained = x["trained"]["rho"]
        cos_dist = cosine_distance(rand, trained)
        l1 = l1_distance(rand, trained)
        w1 = wasserstein_2d_marginal_avg(
            rand, trained, x["random"]["r_edges"], x["random"]["omega_edges"]
        )
        skill_l1 = float(np.sum(np.abs(x["skill"])))
        sep_results[label] = {
            "cos_dist": cos_dist, "l1": l1, "wasserstein": w1,
            "skill_l1": skill_l1,
        }
        print(f"{label:>15}  {cos_dist:>17.4f}  {l1:>14.4f}  "
              f"{w1:>10.4f}  {skill_l1:>12.4f}")

    # Interpretation: cos_dist ≈ 0 → trained ≈ random, no skill spectrum.
    # cos_dist ≫ 0 → trained spectrum is structurally different.

    # (b) between-niche separation: pairwise on each spectrum type.
    print(f"\n=== (b) Between-niche separation (pairwise cos-dist) ===")
    labels = list(envs.keys())
    niche_results = {}
    for kind in ("random", "trained", "skill"):
        print(f"\n  spectrum: {kind}")
        print(f"  {'':>15} " + " ".join(f"{l:>10}" for l in labels))
        D = np.zeros((len(labels), len(labels)))
        for i, li in enumerate(labels):
            for j, lj in enumerate(labels):
                if kind == "skill":
                    a, b = envs[li]["skill"], envs[lj]["skill"]
                else:
                    a, b = envs[li][kind]["rho"], envs[lj][kind]["rho"]
                D[i, j] = cosine_distance(a, b)
            print(f"  {li:>15} " + " ".join(f"{D[i, j]:>10.4f}" for j in range(len(labels))))
        # Off-diagonal mean for one-number summary.
        mask = ~np.eye(len(labels), dtype=bool)
        offdiag_mean = float(D[mask].mean()) if mask.any() else float("nan")
        print(f"    mean off-diagonal cos-dist: {offdiag_mean:.4f}")
        niche_results[kind] = {
            "matrix": D.tolist(), "labels": labels,
            "offdiag_mean": offdiag_mean,
        }

    # (c) Skill-spectrum non-triviality.
    print(f"\n=== (c) Skill-spectrum non-triviality ===")
    print(f"{'env':>15}  {'||skill||_1':>12}  "
          f"{'||trained||_1':>13}  {'||rand||_1':>11}  "
          f"{'skill / trained':>16}")
    for label, x in envs.items():
        s = float(np.sum(np.abs(x["skill"])))
        t = float(np.sum(np.abs(x["trained"]["rho"])))
        r = float(np.sum(np.abs(x["random"]["rho"])))
        print(f"{label:>15}  {s:>12.4f}  {t:>13.4f}  {r:>11.4f}  "
              f"{s/max(t, 1e-12):>16.4f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump({
                "separation_per_env": sep_results,
                "niche_pairwise": niche_results,
                "envs": list(envs.keys()),
            }, fh, indent=2)
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
