#!/usr/bin/env python3
"""Cross-spectrum projection check — does the DMD bank from spectrum X
cover spectrum X's modes better than spectrum Y's bank does?

This is the *skill-specificity* test. Existing same-spectrum projection
ablations (analysis/dmd_stu_ablation.py) only show that DMD-phase wins on
the modes it picked itself. That is filter-bank coverage, not skill
specificity. To show skill specificity we ask:

  Cell (bank_source, target_source) =
      mean projection score of bank built from spectrum bank_source
      onto the top high-residual mode signals of spectrum target_source.

If the diagonal (bank from X, target from X) outperforms the off-diagonal
(bank from X, target from Y), then DMD-phase init from a TRAINED-policy
spectrum genuinely captures something the random-action spectrum misses,
and vice versa — i.e. the skill-spectrum story.

Output: a 3x3 numerical table + saved .npz.

Usage
-----
    python analysis/dmd_stu_cross_spectrum.py \\
        --spectra data/spectra/humanoid_random.npz \\
                  data/spectra/humanoid_policy_closedloop.npz \\
                  data/spectra/humanoid_policy_stoch.npz \\
        --L 256 --H 4 --n-phases 8 \\
        --min-phase-hz 0.5 --target-r 0.95 \\
        --output data/spectra/cross_spectrum_humanoid.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from dmd_stu_init import (   # noqa: E402
    build_dmd_stu_filterbank,
    filter_projection_score,
    get_spectral_filters,
    lds_impulse_response,
    select_dmd_phases,
    _load_phase_ranking_data,
)


def _resolve_weights(data: dict, rank_by_arg: str) -> tuple[str, str, np.ndarray | None]:
    """Mirrors the resolution logic in dmd_stu_init.main()."""
    if rank_by_arg == "auto":
        if data["preferred_energy_field"] is not None:
            return ("energy", data["preferred_energy_field"],
                    data[data["preferred_energy_field"]])
        return ("magnitude", "magnitude", None)
    if rank_by_arg == "energy":
        if data["preferred_energy_field"] is None:
            raise SystemExit("--rank-by=energy needs energy fields in npz")
        return ("energy", data["preferred_energy_field"],
                data[data["preferred_energy_field"]])
    if rank_by_arg == "amplitude":
        if data["mode_amplitudes"] is None:
            raise SystemExit("--rank-by=amplitude needs mode_amplitudes")
        return ("amplitude", "mode_amplitudes", data["mode_amplitudes"])
    return ("magnitude", "magnitude", None)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spectra", type=Path, nargs="+", required=True,
                   help="Two or more env-spectrum .npz paths.")
    p.add_argument("--labels", nargs="*", default=None,
                   help="Pretty-print label per spectrum (default: filename stem).")
    p.add_argument("--L", type=int, default=256)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--n-phases", type=int, default=8,
                   help="Number of DMD phases per bank (q).")
    p.add_argument("--n-target-modes", type=int, default=8,
                   help="Number of target modes from each target spectrum to "
                        "project (each becomes 2 signals: cos + sin).")
    p.add_argument("--rank-by", default="auto",
                   choices=("auto", "energy", "amplitude", "magnitude"))
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--score-mode", default="energy_residual",
                   choices=("energy", "energy_residual"))
    p.add_argument("--min-phase-hz", type=float, default=0.5)
    p.add_argument("--max-phase-hz", type=float, default=None)
    p.add_argument("--theta-min", type=float, default=1e-3)
    p.add_argument("--target-r", type=float, default=0.95,
                   help="Decay rate of synthetic target impulse responses.")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    if len(args.spectra) < 2:
        raise SystemExit("Need at least 2 spectra to make a cross-spectrum table.")

    labels = args.labels if args.labels else [s.stem for s in args.spectra]
    if len(labels) != len(args.spectra):
        raise SystemExit(
            f"--labels length {len(labels)} != --spectra length {len(args.spectra)}"
        )

    # Load every spectrum, resolve weights, get dt.
    loaded = []
    for path in args.spectra:
        data = _load_phase_ranking_data(path)
        rank_by, ws, weights = _resolve_weights(data, args.rank_by)
        dt = float(np.load(path, allow_pickle=True)["dt"])
        loaded.append({
            "path": path, "label": None,  # filled below
            "eigvals": data["eigenvalues"],
            "weights": weights, "weight_source": ws, "rank_by": rank_by,
            "dt": dt,
        })
    for i, lbl in enumerate(labels):
        loaded[i]["label"] = lbl

    # Use a single radial bank — all variants share the SAME standard STU
    # bank because the radial part is what we're "subtracting" via the
    # residual scoring.
    radial = get_spectral_filters(args.L, args.H, use_hankel_L=False)

    # ---------- Build per-spectrum BANKS ----------
    banks: list[np.ndarray] = []
    bank_diags: list[dict] = []
    for spec in loaded:
        bank, info = build_dmd_stu_filterbank(
            seq_len=args.L, num_eigh=args.H,
            eigenvalues=spec["eigvals"],
            mode_weights=spec["weights"],
            n_phases=args.n_phases,
            rank_by=spec["rank_by"],
            gamma=args.gamma,
            score_mode=args.score_mode,
            dt=spec["dt"],
            min_phase_hz=args.min_phase_hz,
            max_phase_hz=args.max_phase_hz,
            return_diagnostics=True,
            include_radial=True,
            include_cos=True, include_sin=True,
            theta_min=args.theta_min,
        )
        banks.append(bank)
        bank_diags.append(info)
        print(f"Built bank from {spec['label']}: {info['n_phases_used']} of "
              f"{args.n_phases} phases used; F_total={info['n_total_filters']}; "
              f"phases (Hz) = "
              f"{info['phases']/(2*np.pi*spec['dt'])}")

    # ---------- Build per-spectrum TARGETS ----------
    # For target spectrum T, pick its top n_target_modes by the SAME
    # energy_residual score (against the shared radial bank). Each chosen
    # mode contributes a cos + sin LDS impulse response.
    targets_per_spec: list[np.ndarray] = []
    target_meta_per_spec: list[list[dict]] = []
    for spec in loaded:
        phases, mags, diag = select_dmd_phases(
            spec["eigvals"],
            n_phases=args.n_target_modes,
            theta_min=args.theta_min,
            mode_weights=spec["weights"],
            rank_by=spec["rank_by"],
            gamma=args.gamma,
            score_mode=args.score_mode,
            radial_filters=radial,
            dt=spec["dt"],
            min_phase_hz=args.min_phase_hz,
            max_phase_hz=args.max_phase_hz,
            return_diagnostics=True,
        )
        if len(phases) == 0:
            raise SystemExit(
                f"Spectrum {spec['label']} has no modes passing "
                f"--min-phase-hz={args.min_phase_hz} cutoff. Lower it or "
                f"pick another spectrum."
            )
        # Build cos+sin signals at each chosen phase.
        sigs: list[np.ndarray] = []
        meta: list[dict] = []
        for theta, mag in zip(phases, mags):
            r_eff = float(min(mag, 0.999))
            sigs.append(lds_impulse_response(args.L, r_eff, float(theta), kind="cos"))
            sigs.append(lds_impulse_response(args.L, r_eff, float(theta), kind="sin"))
            meta.append({"theta": float(theta), "mag": float(mag),
                         "freq_hz": float(theta) / (2.0 * np.pi * spec["dt"]),
                         "kind": "cos"})
            meta.append({"theta": float(theta), "mag": float(mag),
                         "freq_hz": float(theta) / (2.0 * np.pi * spec["dt"]),
                         "kind": "sin"})
        targets_per_spec.append(np.stack(sigs, axis=1))  # (L, 2*K_target)
        target_meta_per_spec.append(meta)
        print(f"  {spec['label']} target signals: {len(meta)} "
              f"(top {len(phases)} modes × cos+sin)")

    # ---------- Score each (bank_i, target_j) pair ----------
    n = len(loaded)
    score_table = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            tgt = targets_per_spec[j]
            scores = np.array([
                filter_projection_score(banks[i], tgt[:, k])
                for k in range(tgt.shape[1])
            ])
            score_table[i, j] = float(scores.mean())

    # ---------- Print + interpret ----------
    print(f"\n=== Cross-spectrum projection score (mean over target signals) ===")
    print(f"  L={args.L}, H={args.H}, q={args.n_phases}, "
          f"score_mode={args.score_mode}, min_phase_hz={args.min_phase_hz}")
    header = "  bank \\ target".ljust(28) + " ".join(f"{lbl:>22}" for lbl in labels)
    print(header)
    for i in range(n):
        row = "  " + (labels[i]).ljust(26)
        for j in range(n):
            row += f"{score_table[i, j]:>22.6f}"
        print(row)

    # Diagonal vs off-diagonal: the skill-specificity headline.
    diag = np.diag(score_table)
    off_diag = score_table.copy()
    np.fill_diagonal(off_diag, np.nan)
    off_mean = np.nanmean(off_diag)
    print(f"\n  diagonal mean (bank covers its OWN modes): {diag.mean():.6f}")
    print(f"  off-diagonal mean (cross-spectrum):        {off_mean:.6f}")
    print(f"  Δ diagonal − off-diagonal:                 "
          f"{diag.mean() - off_mean:+.6f}")

    # Per-row "premium": how much the diagonal beats the best off-diagonal
    # in that row. This is the cleanest per-bank specificity statement.
    print(f"\n  Per-bank specificity (diag − max off-diag in row):")
    for i in range(n):
        row = score_table[i].copy()
        diag_val = row[i]
        row[i] = -np.inf
        best_off = row.max()
        delta = diag_val - best_off
        marker = "  ← skill-specific" if delta > 0 else "  (NOT skill-specific)"
        print(f"    {labels[i]:>30}: diag={diag_val:.6f}, "
              f"best_off={best_off:.6f}, Δ={delta:+.6f}{marker}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.output,
            score_table=score_table,
            labels=np.array(labels, dtype="U64"),
            spectra_paths=np.array([str(p) for p in args.spectra], dtype="U256"),
            L=np.int64(args.L),
            H=np.int64(args.H),
            q=np.int64(args.n_phases),
            n_target_modes=np.int64(args.n_target_modes),
            score_mode=np.array(args.score_mode),
            min_phase_hz=np.float64(args.min_phase_hz),
            gamma=np.float64(args.gamma),
            target_r=np.float64(args.target_r),
            diagonal_mean=np.float64(diag.mean()),
            off_diagonal_mean=np.float64(off_mean),
            specificity_delta=np.float64(diag.mean() - off_mean),
        )
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
