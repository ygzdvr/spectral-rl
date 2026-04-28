#!/usr/bin/env python3
"""Matched-capacity ablation for the DMD-phase STU init.

For a fair comparison against the algorithmic centerpiece in ROADMAP §6
Phase 3, every variant uses the SAME total filter count
F = H · (1 + 2·q), where H is the number of Hankel filters and q is the
number of phases.

Variants
--------
1. ``default-large``  : (1 + 2q)·H standard Hankel filters, no modulation.
                        This is just "more STU eigenvectors at the same L".
2. ``random-phase``   : H Hankel + 2qH modulated, phases ~ Uniform(0, π).
3. ``uniform-grid``   : H Hankel + 2qH modulated, phases θ_p = p·π/(q+1).
4. ``dmd-phase``      : H Hankel + 2qH modulated, phases from env spectrum
                        (the proposed init).

Targets
-------
Each target is a stable LDS impulse response μ_{r, θ}(t) = (1−r)·r^t·cos(θt)
or sin(θt) at one of:
- ``--target-from-spectrum``  : uses the top DMD phases from --env-spectrum
- ``--target-grid``           : equally-spaced θ ∈ [0, π]
- ``--target-from-file``      : custom (theta, r) list

Score = energy of target within span(filters), via QR projection. We report
the per-target score for each variant and the average across the target
suite. The DMD-phase variant should win on targets at its chosen phases by
a wide margin and lose on phases off its grid — that's the definition of
specificity, not a bug.

Usage
-----
    python analysis/dmd_stu_ablation.py \\
        --env-spectrum data/spectra/humanoid_policy_stoch.npz \\
        --L 32 --H 16 --n-phases 4 \\
        --output data/ablation/humanoid_stoch_q4.npz

Each variant is reseeded for ``--n-random-seeds`` random-phase samples; we
report mean ± std across seeds (matters for ``random-phase`` only).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Allow running as `python analysis/dmd_stu_ablation.py ...` from repo root
# OR from the analysis/ directory, OR via `from analysis import ...`.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from dmd_stu_init import (   # noqa: E402
    build_dmd_stu_filterbank,
    filter_projection_score,
    get_spectral_filters,
    lds_impulse_response,
    phase_modulate_filters,
    select_dmd_phases,
    _load_phase_ranking_data,
)


# =============================================================================
# Variant builders — all return shape (L, F) with F = H·(1+2q).
# =============================================================================

def build_default_large(L: int, H: int, q: int, *, use_hankel_L: bool = False) -> np.ndarray:
    """(1+2q)·H Hankel-SVD filters, no modulation."""
    n_filters = H * (1 + 2 * q)
    return get_spectral_filters(L, n_filters, use_hankel_L=use_hankel_L)


def build_random_phase(
    L: int, H: int, q: int, *, rng: np.random.Generator,
    use_hankel_L: bool = False, theta_min: float = 1e-3,
) -> np.ndarray:
    """H Hankel + 2qH modulated with phases ~ Uniform(theta_min, π).

    Lower-bounded at theta_min to avoid θ=0 (which collapses cos to the
    radial filter and zeroes out the sin partner — wasted capacity).
    """
    phi = get_spectral_filters(L, H, use_hankel_L=use_hankel_L)
    phases = rng.uniform(theta_min, np.pi, size=q)
    modulated = phase_modulate_filters(phi, phases, include_cos=True, include_sin=True)
    return np.concatenate([phi, modulated], axis=1)


def build_uniform_grid(
    L: int, H: int, q: int, *, use_hankel_L: bool = False,
) -> np.ndarray:
    """H Hankel + 2qH modulated with phases θ_p = p·π/(q+1) for p=1..q."""
    phi = get_spectral_filters(L, H, use_hankel_L=use_hankel_L)
    phases = np.array([(p + 1) * np.pi / (q + 1) for p in range(q)])
    modulated = phase_modulate_filters(phi, phases, include_cos=True, include_sin=True)
    return np.concatenate([phi, modulated], axis=1)


def build_dmd_phase(
    L: int, H: int, q: int, *,
    eigenvalues: np.ndarray,
    mode_weights: Optional[np.ndarray],
    rank_by: str,
    gamma: float,
    score_mode: str = "energy_residual",
    dt: Optional[float] = None,
    min_phase_hz: Optional[float] = None,
    max_phase_hz: Optional[float] = None,
    use_hankel_L: bool = False,
    theta_min: float = 1e-3,
) -> tuple[np.ndarray, dict]:
    """The proposed init — phases from env DMD spectrum."""
    bank, info = build_dmd_stu_filterbank(
        seq_len=L, num_eigh=H,
        eigenvalues=eigenvalues,
        mode_weights=mode_weights,
        n_phases=q,
        rank_by=rank_by,
        gamma=gamma,
        score_mode=score_mode,
        dt=dt,
        min_phase_hz=min_phase_hz,
        max_phase_hz=max_phase_hz,
        return_diagnostics=True,
        use_hankel_L=use_hankel_L,
        include_radial=True,
        include_cos=True, include_sin=True,
        theta_min=theta_min,
    )
    return bank, info


# =============================================================================
# Targets
# =============================================================================

def make_target_signals(
    L: int, thetas: np.ndarray, *, r: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Build a target suite of LDS impulse responses.

    Returns:
        targets:   (L, 2*len(thetas)) — cos and sin stacked per θ.
        labels:    (2*len(thetas),) string labels.
        meta:      list of {"theta": ..., "kind": "cos"|"sin"}.
    """
    pieces: list[np.ndarray] = []
    labels: list[str] = []
    meta: list[dict] = []
    for theta in thetas:
        for kind in ("cos", "sin"):
            pieces.append(lds_impulse_response(L, r, float(theta), kind=kind))
            labels.append(f"θ={theta:.3f}_{kind}")
            meta.append({"theta": float(theta), "kind": kind, "r": float(r)})
    targets = np.stack(pieces, axis=1)
    return targets, np.array(labels), meta


# =============================================================================
# Driver
# =============================================================================

def run_ablation(
    L: int, H: int, q: int, *,
    eigenvalues: np.ndarray,
    mode_weights: Optional[np.ndarray],
    weight_source: str,
    rank_by: str,
    gamma: float,
    targets: np.ndarray,
    target_labels: np.ndarray,
    target_meta: list[dict],
    n_random_seeds: int,
    use_hankel_L: bool,
    theta_min: float,
    score_mode: str = "energy_residual",
    dt: Optional[float] = None,
    min_phase_hz: Optional[float] = None,
    max_phase_hz: Optional[float] = None,
    base_seed: int = 0,
) -> dict:
    """Build all variants, score them on the targets, return a dict."""
    F_total = H * (1 + 2 * q)

    # Projection scores require F_total < L — otherwise every bank can
    # span R^L and all variants saturate at 1.0 on every target. The
    # algorithmic claim "DMD-phase phase-init covers env modes better" is
    # downstream-validated by running the actual policy; this script is a
    # synthetic sanity check, only meaningful when F_total < L.
    if F_total >= L:
        raise ValueError(
            f"F_total = H·(1+2q) = {H}·{1+2*q} = {F_total} ≥ L = {L}. "
            f"Projection-score ablation is uninformative when the filter "
            f"bank can span all of R^L (which happens at F ≥ L for any "
            f"variant with sufficient rank). Use a larger L (try "
            f"L ≥ {2 * F_total}) or a smaller H, q. For the actual STU "
            f"L=32 use case, evaluate the init downstream via training, "
            f"not via this script."
        )

    # 1. default-large.
    bank_default = build_default_large(L, H, q, use_hankel_L=use_hankel_L)
    assert bank_default.shape == (L, F_total), (bank_default.shape, F_total)

    # 2. uniform-grid.
    bank_uniform = build_uniform_grid(L, H, q, use_hankel_L=use_hankel_L)
    assert bank_uniform.shape == (L, F_total), (bank_uniform.shape, F_total)

    # 3. random-phase — average across seeds.
    rng = np.random.default_rng(base_seed)
    random_seeds: list[np.ndarray] = []
    for s in range(n_random_seeds):
        seed_rng = np.random.default_rng(base_seed + s)
        bank_rand = build_random_phase(
            L, H, q, rng=seed_rng,
            use_hankel_L=use_hankel_L, theta_min=theta_min,
        )
        assert bank_rand.shape == (L, F_total), (bank_rand.shape, F_total)
        random_seeds.append(bank_rand)

    # 4. dmd-phase.
    bank_dmd, info_dmd = build_dmd_phase(
        L, H, q,
        eigenvalues=eigenvalues, mode_weights=mode_weights,
        rank_by=rank_by, gamma=gamma,
        score_mode=score_mode,
        dt=dt, min_phase_hz=min_phase_hz, max_phase_hz=max_phase_hz,
        use_hankel_L=use_hankel_L, theta_min=theta_min,
    )
    # If too few phases passed the cutoffs, dmd-phase may have fewer than
    # F_total filters. Pad with extra Hankel SVD filters to match.
    if bank_dmd.shape[1] < F_total:
        n_pad = F_total - bank_dmd.shape[1]
        # Take a fresh extended Hankel basis for the pad to avoid duplicating
        # the existing radial filters in the bank.
        pad = get_spectral_filters(L, H + n_pad, use_hankel_L=use_hankel_L)[:, H:]
        bank_dmd = np.concatenate([bank_dmd, pad], axis=1)
    assert bank_dmd.shape == (L, F_total), (bank_dmd.shape, F_total)

    # Score everything.
    def score_bank(bank: np.ndarray) -> np.ndarray:
        return np.array([
            filter_projection_score(bank, targets[:, i])
            for i in range(targets.shape[1])
        ])

    s_default = score_bank(bank_default)
    s_uniform = score_bank(bank_uniform)
    s_random_per = np.stack([score_bank(b) for b in random_seeds], axis=0)
    s_random_mean = s_random_per.mean(axis=0)
    s_random_std = s_random_per.std(axis=0)
    s_dmd = score_bank(bank_dmd)

    return {
        "L": int(L),
        "H": int(H),
        "q": int(q),
        "F_total": int(F_total),
        "rank_by": rank_by,
        "gamma": float(gamma),
        "score_mode": score_mode,
        "min_phase_hz": (-1.0 if min_phase_hz is None else float(min_phase_hz)),
        "max_phase_hz": (-1.0 if max_phase_hz is None else float(max_phase_hz)),
        "weight_source": weight_source,
        "use_hankel_L": bool(use_hankel_L),
        "theta_min": float(theta_min),
        "base_seed": int(base_seed),
        "n_random_seeds": int(n_random_seeds),
        "target_labels": target_labels,
        "target_thetas": np.array([m["theta"] for m in target_meta]),
        "target_kinds": np.array([m["kind"] for m in target_meta]),
        # Per-target scores (length = n_targets).
        "score_default_large": s_default,
        "score_uniform_grid": s_uniform,
        "score_random_phase_mean": s_random_mean,
        "score_random_phase_std": s_random_std,
        "score_random_phase_per_seed": s_random_per,
        "score_dmd_phase": s_dmd,
        # Aggregates (mean across all targets).
        "agg_default_large": float(s_default.mean()),
        "agg_uniform_grid": float(s_uniform.mean()),
        "agg_random_phase": float(s_random_mean.mean()),
        "agg_dmd_phase": float(s_dmd.mean()),
        # Bank info (for the dmd variant only — the others are deterministic
        # from L/H/q/seed and don't need to be reread).
        "dmd_phases": info_dmd["phases"],
        "dmd_phase_magnitudes": info_dmd["magnitudes"],
        "dmd_n_phases_used": int(info_dmd["n_phases_used"]),
    }


def print_results(r: dict, dt: Optional[float] = None) -> None:
    print(f"\n=== DMD-STU ablation (L={r['L']}, H={r['H']}, q={r['q']}, "
          f"F_total={r['F_total']}) ===")
    print(f"  rank_by={r['rank_by']}, gamma={r['gamma']}, "
          f"weight_source={r['weight_source']}")
    print(f"  DMD phases used: {r['dmd_n_phases_used']} of {r['q']} requested")
    if r["dmd_n_phases_used"] > 0:
        if dt is not None:
            freqs_hz = r["dmd_phases"] / (2.0 * np.pi * dt)
            print(f"  DMD phases (rad/step): {r['dmd_phases']}")
            print(f"  DMD freqs   (Hz):      {freqs_hz}")
        else:
            print(f"  DMD phases (rad/step): {r['dmd_phases']}")

    n_targets = len(r["target_labels"])
    print(f"\n  Per-target projection scores (n_targets={n_targets}):")
    print(f"  {'target':>22} {'default':>10} {'uniform':>10} "
          f"{'random':>16} {'DMD':>10} {'DMD−best':>10}")
    others_stack = np.stack(
        [r["score_default_large"], r["score_uniform_grid"],
         r["score_random_phase_mean"]], axis=0
    )
    best_other = others_stack.max(axis=0)
    for i, label in enumerate(r["target_labels"]):
        rand_str = (f"{r['score_random_phase_mean'][i]:.4f}"
                    f"±{r['score_random_phase_std'][i]:.3f}")
        delta = r["score_dmd_phase"][i] - best_other[i]
        print(
            f"  {label:>22} "
            f"{r['score_default_large'][i]:>10.4f} "
            f"{r['score_uniform_grid'][i]:>10.4f} "
            f"{rand_str:>16} "
            f"{r['score_dmd_phase'][i]:>10.4f} "
            f"{delta:>+10.4f}"
        )

    print(f"\n  Aggregate (mean across targets):")
    print(f"    default-large : {r['agg_default_large']:.4f}")
    print(f"    uniform-grid  : {r['agg_uniform_grid']:.4f}")
    print(f"    random-phase  : {r['agg_random_phase']:.4f}")
    print(f"    DMD-phase     : {r['agg_dmd_phase']:.4f}")
    deltas = {
        "vs default-large": r["agg_dmd_phase"] - r["agg_default_large"],
        "vs uniform-grid":  r["agg_dmd_phase"] - r["agg_uniform_grid"],
        "vs random-phase":  r["agg_dmd_phase"] - r["agg_random_phase"],
    }
    print(f"    Δ DMD-phase ...:")
    for k, v in deltas.items():
        print(f"      {k:<18}{v:>+8.4f}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--env-spectrum", type=Path, required=True,
                   help="Path to env-spectrum .npz from analysis/env_spectrum.py.")
    p.add_argument("--L", type=int, default=256,
                   help="Filter length. NOTE: must satisfy "
                        "L > H·(1+2·n_phases); larger L gives a more "
                        "informative score (see hard-fail in run_ablation).")
    p.add_argument("--H", type=int, default=8,
                   help="Number of Hankel filters per variant.")
    p.add_argument("--n-phases", type=int, default=4,
                   help="Number of DMD phases q. Total filters per variant "
                        "= H·(1+2q).")
    p.add_argument("--rank-by", default="auto",
                   choices=("auto", "energy", "amplitude", "magnitude"),
                   help="See analysis/dmd_stu_init.py.")
    p.add_argument("--gamma", type=float, default=1.0,
                   help="See analysis/dmd_stu_init.py.")
    p.add_argument("--theta-min", type=float, default=1e-3,
                   help="Reject phases with |arg(λ)| ≤ this.")
    p.add_argument("--score-mode", default="energy_residual",
                   choices=("energy", "energy_residual"),
                   help="'energy_residual' (default): score = w·|λ|^γ · "
                        "radial_residual — picks modes the radial bank "
                        "doesn't already cover. 'energy': score = w·|λ|^γ "
                        "(may collapse to drift modes).")
    p.add_argument("--min-phase-hz", type=float, default=None,
                   help="Reject candidate modes below this frequency (Hz).")
    p.add_argument("--max-phase-hz", type=float, default=None,
                   help="Reject candidate modes above this frequency (Hz).")
    p.add_argument("--use-hankel-L", action="store_true")
    p.add_argument("--n-random-seeds", type=int, default=16,
                   help="Number of random-phase seeds to average over.")
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--target-source", default="dmd",
                   choices=("dmd", "uniform"),
                   help="'dmd' (default) uses the env's DMD phases as targets "
                        "— measures how well each variant captures the modes "
                        "actually present in the env. 'uniform' uses an "
                        "equally-spaced θ grid for unbiased benchmarking.")
    p.add_argument("--n-targets", type=int, default=8,
                   help="Number of distinct target phases (each becomes 2 "
                        "targets: one cos and one sin signal).")
    p.add_argument("--target-r", type=float, default=0.95,
                   help="Decay rate r of the target LDS impulse responses.")
    p.add_argument("--output", type=Path, default=None,
                   help="Optional .npz to save the full result to.")
    args = p.parse_args()

    data = _load_phase_ranking_data(args.env_spectrum)
    eigvals = data["eigenvalues"]

    # Resolve weights + rank_by — same logic as dmd_stu_init.main().
    if args.rank_by == "auto":
        if data["preferred_energy_field"] is not None:
            rank_by = "energy"
            weight_source = data["preferred_energy_field"]
            weights = data[weight_source]
        else:
            rank_by = "magnitude"
            weight_source = "magnitude"
            weights = None
    elif args.rank_by == "energy":
        if data["preferred_energy_field"] is None:
            raise SystemExit(
                f"--rank-by=energy requires mode_energy_timeseries or "
                f"mode_energy in {args.env_spectrum}."
            )
        rank_by = "energy"
        weight_source = data["preferred_energy_field"]
        weights = data[weight_source]
    elif args.rank_by == "amplitude":
        if data["mode_amplitudes"] is None:
            raise SystemExit(
                f"--rank-by=amplitude requires mode_amplitudes in "
                f"{args.env_spectrum}."
            )
        rank_by = "amplitude"
        weight_source = "mode_amplitudes"
        weights = data["mode_amplitudes"]
    else:
        rank_by = "magnitude"
        weight_source = "magnitude"
        weights = None

    # Get dt from spectrum file if present, for Hz reporting + band filter.
    d = np.load(args.env_spectrum, allow_pickle=True)
    dt = float(d["dt"]) if "dt" in d.files else None

    print(f"Loaded {len(eigvals)} eigenvalues from {args.env_spectrum}")
    print(f"  rank_by={rank_by}, gamma={args.gamma}, weight source={weight_source}")
    print(f"  score_mode={args.score_mode}")
    if args.min_phase_hz is not None or args.max_phase_hz is not None:
        lo = args.min_phase_hz if args.min_phase_hz is not None else 0.0
        hi = args.max_phase_hz if args.max_phase_hz is not None else float("inf")
        print(f"  Hz band filter: [{lo:.3f}, {hi:.3f}] Hz")

    # Choose target phases.
    if args.target_source == "dmd":
        # Pick top n_targets DMD phases via select_dmd_phases (same routine
        # the algorithm uses, just with a different cutoff). Use the SAME
        # score_mode so the targets are the modes we're trying to capture.
        # Build the radial bank once for the diagnostic.
        radial = get_spectral_filters(args.L, args.H,
                                       use_hankel_L=args.use_hankel_L)
        target_phases, _target_mags = select_dmd_phases(
            eigvals, n_phases=args.n_targets,
            theta_min=args.theta_min, mode_weights=weights,
            rank_by=rank_by, gamma=args.gamma,
            score_mode=args.score_mode,
            radial_filters=radial,
            dt=dt,
            min_phase_hz=args.min_phase_hz,
            max_phase_hz=args.max_phase_hz,
        )
        if len(target_phases) == 0:
            raise SystemExit(
                "No DMD targets pass theta_min — env has no oscillatory modes "
                "above the cutoff. Lower --theta-min or use --target-source=uniform."
            )
    else:
        target_phases = np.linspace(
            args.theta_min, np.pi - 1e-3, args.n_targets
        )

    print(f"  target_source={args.target_source}, n_targets={len(target_phases)} "
          f"phases × 2 (cos+sin) = {2 * len(target_phases)} signals")

    targets, labels, meta = make_target_signals(
        args.L, target_phases, r=args.target_r
    )

    result = run_ablation(
        L=args.L, H=args.H, q=args.n_phases,
        eigenvalues=eigvals, mode_weights=weights,
        weight_source=weight_source, rank_by=rank_by, gamma=args.gamma,
        score_mode=args.score_mode,
        dt=dt,
        min_phase_hz=args.min_phase_hz,
        max_phase_hz=args.max_phase_hz,
        targets=targets, target_labels=labels, target_meta=meta,
        n_random_seeds=args.n_random_seeds,
        use_hankel_L=args.use_hankel_L,
        theta_min=args.theta_min,
        base_seed=args.base_seed,
    )

    print_results(result, dt=dt)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Numpy can't savez a list-of-dicts directly; flatten target_meta.
        save_kwargs = {k: v for k, v in result.items() if k != "target_kinds"}
        save_kwargs["target_kinds"] = np.array(
            [m["kind"] for m in meta], dtype="U8"
        )
        save_kwargs["source_spectrum_path"] = np.array(str(args.env_spectrum))
        if dt is not None:
            save_kwargs["dt"] = np.float64(dt)
        np.savez(args.output, **save_kwargs)
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
