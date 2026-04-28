#!/usr/bin/env python3
"""Generate matched-capacity filter banks for the DMD-phase RL ablation.

Variants
--------
1. ``default-large``        — H_total = F standard σ-weighted Hankel filters
                              (no phase modulation). Saved explicitly so we
                              can apply scale-normalization controls.
2. ``default-large-scaled`` — same content as default-large, multiplied by
                              the global scalar that brings its Frobenius
                              norm up to a bank-loaded variant's. Lets us
                              isolate "did the previous result come from
                              spectral alignment or from 2× scale at init?"
3. ``uniform-grid``         — H Hankel + 2qH modulated, phases θ_p = p·π/(q+1).
4. ``random-phase``         — H Hankel + 2qH modulated, phases ~ U(θ_min, π).
5. ``band-uniform``         — same as uniform-grid but phases sampled from
                              the SAME [min_phase_hz, max_phase_hz] band
                              that DMD candidates were drawn from.
6. ``band-random``          — same as random-phase but band-restricted.
7. ``dmd-phase-energy``           — H Hankel + 2qH modulated, phases from
                                    --env-spectrum, ranked by energy.
8. ``dmd-phase-energy-residual``  — same but ranked by energy × radial_residual.

Normalization modes (--norm)
----------------------------
- ``none``                       : save the bank as built. (Default-large
                                   is at the natural σ-weighted Frob; the
                                   modulated variants are at ~2× default.)
- ``frob_to_default``            : rescale the entire bank by a single
                                   scalar so its Frobenius norm equals the
                                   default-large bank's. Preserves filter
                                   shape and relative weighting.
- ``column_then_frob_to_default``: unit-normalize each column first
                                   (drops the σ_h^{1/4} weighting!), then
                                   rescale the whole bank to default's Frob.
                                   Use only as a control — it changes the
                                   theoretical interpretation of φ_h.

Optional residualization (--residualize-modulated)
--------------------------------------------------
Greedy Gram-Schmidt-style step. After building the modulated filters,
subtract from each its projection onto (radial bank ∪ previously selected
modulated filters), then normalize. Forces modulated filters to add NEW
directions to the bank's span instead of replicating the radial part.
Only meaningful when phases are very low and cos(θt) ≈ 1 over t ∈ [0, L).

Saved metadata per bank
-----------------------
``frob_norm``, ``mean_l2``, ``std_l2``, ``max_pairwise_coherence``,
``gram_effective_rank``, ``normalization_mode``, ``residualize_modulated``,
``phases``, ``magnitudes`` (when applicable), ``label``,
``source_spectrum_path``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_HERE = Path(__file__).resolve().parents[2] / "analysis"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from dmd_stu_init import (   # noqa: E402
    build_dmd_stu_filterbank,
    get_spectral_filters,
    phase_modulate_filters,
    select_dmd_phases,
    _load_phase_ranking_data,
)


# =============================================================================
# Stats helpers
# =============================================================================

def bank_stats(bank: np.ndarray) -> dict:
    """Frob, per-column L2, max pairwise coherence, gram-effective-rank."""
    bank = np.asarray(bank, dtype=np.float64)
    L, F = bank.shape
    l2 = np.linalg.norm(bank, axis=0)               # (F,)
    frob = float(np.linalg.norm(bank, ord="fro"))
    bn = bank / (l2[None, :] + 1e-12)
    G = bn.T @ bn                                    # (F, F) cos-sim matrix
    np.fill_diagonal(G, 0.0)
    max_coh = float(np.abs(G).max())
    # Effective rank from Gram singular values: exp(H(p)) where p = s_i/Σs_j.
    s = np.linalg.svd(bank, compute_uv=False)
    p = s / (s.sum() + 1e-12)
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    return {
        "frob": frob,
        "mean_l2": float(l2.mean()),
        "std_l2": float(l2.std()),
        "max_coh": max_coh,
        "gram_eff_rank": eff_rank,
    }


# =============================================================================
# Normalization
# =============================================================================

def normalize_bank(
    bank: np.ndarray, *, mode: str, target_frob: Optional[float],
) -> np.ndarray:
    """Apply the requested normalization to ``bank``.

    Args:
        bank: (L, F) float
        mode: "none" | "frob_to_default" | "column_then_frob_to_default"
        target_frob: required for non-none modes — the Frob norm to scale to.
            Pass the default-large bank's Frob.
    """
    if mode == "none":
        return bank
    if target_frob is None:
        raise ValueError(f"target_frob is required for mode={mode!r}")
    if mode == "frob_to_default":
        cur = float(np.linalg.norm(bank, ord="fro"))
        return bank * (target_frob / max(cur, 1e-12))
    if mode == "column_then_frob_to_default":
        # Step 1: per-column unit-L2.
        col_l2 = np.linalg.norm(bank, axis=0, keepdims=True)
        bank_unit = bank / np.maximum(col_l2, 1e-12)
        # Step 2: scale the unit-column bank's Frob to the target.
        cur = float(np.linalg.norm(bank_unit, ord="fro"))
        return bank_unit * (target_frob / max(cur, 1e-12))
    raise ValueError(f"unknown norm mode {mode!r}")


# =============================================================================
# Greedy residualization of modulated filters
# =============================================================================

def residualize_modulated(
    radial: np.ndarray, modulated: np.ndarray, *, eps: float = 1e-9,
) -> np.ndarray:
    """Residualize modulated filters against radial + already-orthogonalized ones.

    Walks columns of ``modulated`` in order. For each, subtract its
    projection onto the span of (radial cols ∪ previously kept modulated
    cols), then unit-normalize. If a column collapses to ~0 (because it's
    fully spanned by what came before), drop it and continue — the caller
    pads the bank back up to F if needed.

    Returns a bank with the SAME number of columns as ``modulated``, but
    columns past the effective-rank limit are zero. Caller can choose to
    drop them or keep zero columns (they contribute nothing to the span).
    """
    L = radial.shape[0]
    Q, _ = np.linalg.qr(radial)            # orthonormal basis of radial span
    out = np.zeros_like(modulated)
    for j in range(modulated.shape[1]):
        v = modulated[:, j].copy()
        # Project out current Q.
        v = v - Q @ (Q.T @ v)
        n = np.linalg.norm(v)
        if n < eps:
            continue  # column collapsed; leave as zero
        v = v / n
        out[:, j] = v
        # Append v to Q (cheap rank-1 update via stacking + QR).
        Q = np.concatenate([Q, v[:, None]], axis=1)
    return out


def build_residualized_full_rank_bank(
    L: int, H: int, phases: np.ndarray, F_total: int,
    *, use_hankel_L: bool = False,
    rel_threshold: float = 1e-3,
) -> tuple[np.ndarray, dict]:
    """Build a residualized bank with EXACTLY F_total full-rank columns.

    Layout:
      - First H columns: σ-weighted top-H Hankel filters (radial), as-is.
      - Next k columns: orthogonalized modulated filters that survived
        Gram-Schmidt against (radial ∪ earlier-accepted modulated).
      - Remaining (F_total - H - k) columns: σ-weighted lower-σ Hankel
        eigvecs (top-F_total minus the H already used), each orthogonalized
        against everything before.

    The pad ensures we hit F_total useful filters even when modulated
    columns collapse (e.g., low-θ duplicates at L=32). Without this pad,
    dmd-residual at L=32, H=4, q=3 yields only ~15 useful columns.

    Returns (bank, info_dict). info_dict reports n_modulated_accepted
    and n_pad_used so the caller can save them in metadata.
    """
    radial = get_spectral_filters(L, H, use_hankel_L=use_hankel_L)
    columns: list[np.ndarray] = [radial[:, h].copy() for h in range(H)]
    Q, _ = np.linalg.qr(radial)            # orthonormal basis for projection

    # 1) Modulated filters, GS-residualized.
    # Relative threshold: a column counts as "non-collapsed" only if its
    # residual has at least rel_threshold * ||v_original|| magnitude. A
    # tiny absolute eps (1e-9) used to accept numerical-noise residuals as
    # unit vectors; later columns then orthogonalized against that noise,
    # cascading garbage. rel_threshold=1e-3 is conservative.
    modulated = phase_modulate_filters(
        radial, phases, include_cos=True, include_sin=True
    )
    n_mod_accepted = 0
    for j in range(modulated.shape[1]):
        if len(columns) >= F_total:
            break
        v = modulated[:, j].copy()
        v_orig_norm = float(np.linalg.norm(v))
        if v_orig_norm < 1e-12:
            continue
        v = v - Q @ (Q.T @ v)
        n = float(np.linalg.norm(v))
        if (n / v_orig_norm) < rel_threshold:
            continue  # residual collapsed (within numerical tolerance)
        v_unit = v / n
        columns.append(v_unit)
        Q = np.concatenate([Q, v_unit[:, None]], axis=1)
        n_mod_accepted += 1

    # 2) Pad with σ-weighted Hankel eigvecs beyond top-H.
    n_pad = 0
    if len(columns) < F_total:
        extended = get_spectral_filters(L, F_total, use_hankel_L=use_hankel_L)
        # extended is (L, F_total) in ascending σ; the LAST H columns are the
        # top-H = our radial; the FIRST (F_total - H) are next-largest σ.
        for j in range(extended.shape[1] - H):
            if len(columns) >= F_total:
                break
            v = extended[:, j].copy()
            v_orig_norm = float(np.linalg.norm(v))
            if v_orig_norm < 1e-12:
                continue
            v = v - Q @ (Q.T @ v)
            n = float(np.linalg.norm(v))
            if (n / v_orig_norm) < rel_threshold:
                continue
            v_unit = v / n
            columns.append(v_unit)
            Q = np.concatenate([Q, v_unit[:, None]], axis=1)
            n_pad += 1

    if len(columns) < F_total:
        raise RuntimeError(
            f"Could not fill F_total={F_total} orthogonal columns at L={L}, "
            f"H={H}; only {len(columns)} accepted. (L < F_total or pathological "
            f"phases.)"
        )

    bank = np.stack(columns, axis=1)
    return bank, {"n_mod_accepted": n_mod_accepted, "n_pad": n_pad}


# =============================================================================
# Save with metadata
# =============================================================================

def _save_bank(
    path: Path, bank: np.ndarray, *, label: str,
    normalization_mode: str, residualize_mod: bool, **extra,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stats = bank_stats(bank)
    save_kwargs = {
        "bank": bank.astype(np.float32),
        "label": np.array(label, dtype="U64"),
        "frob_norm": np.float64(stats["frob"]),
        "mean_l2": np.float64(stats["mean_l2"]),
        "std_l2": np.float64(stats["std_l2"]),
        "max_pairwise_coherence": np.float64(stats["max_coh"]),
        "gram_effective_rank": np.float64(stats["gram_eff_rank"]),
        "normalization_mode": np.array(normalization_mode, dtype="U64"),
        "residualize_modulated": np.array(bool(residualize_mod)),
    }
    for k, v in extra.items():
        if v is None:
            continue
        save_kwargs[k] = (
            np.array(v, dtype="U64") if isinstance(v, str) else np.asarray(v)
        )
    np.savez(path, **save_kwargs)
    print(f"  Saved {path.name:>40}: shape {bank.shape}, "
          f"frob={stats['frob']:.4f} "
          f"meanL2={stats['mean_l2']:.4f} maxCoh={stats['max_coh']:.4f} "
          f"effRank={stats['gram_eff_rank']:.2f} "
          f"norm={normalization_mode} resid={residualize_mod}")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--env-spectrum", type=Path, required=True)
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--H", type=int, default=4,
                   help="Number of Hankel filters PER variant.")
    p.add_argument("--n-phases", type=int, default=3,
                   help="Number of phases q. Total filters F = H·(1+2q).")
    p.add_argument("--min-phase-hz", type=float, default=0.5)
    p.add_argument("--max-phase-hz", type=float, default=None,
                   help="Upper edge of the band (Hz). Default None means "
                        "Nyquist; band-matched baselines clip to "
                        "max(dmd_freq_hz)·1.1 or 5 Hz, whichever is larger.")
    p.add_argument("--theta-min", type=float, default=1e-3)
    p.add_argument("--phase-nms-hz", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--rank-by", default="auto",
                   choices=("auto", "energy", "amplitude", "magnitude"))
    p.add_argument("--random-seed", type=int, default=0,
                   help="Seed for the random-phase / band-random variants. "
                        "Different seeds → different bank files.")
    p.add_argument(
        "--norm", default="frob_to_default",
        choices=("none", "frob_to_default", "column_then_frob_to_default"),
        help="Bank normalization mode (see module docstring).",
    )
    p.add_argument(
        "--residualize-modulated", action="store_true",
        help="Project modulated filters orthogonal to radial + previously "
             "selected modulated filters before normalization.",
    )
    p.add_argument(
        "--scale-up-default-by", type=float, default=2.0,
        help="Scalar applied to the default-large bank to produce the "
             "scaled-up control variant. 2.0 ≈ matches an un-normalized "
             "phase-modulated bank's Frob at H=4, q=3. Set 0 to skip.",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    F_total = args.H * (1 + 2 * args.n_phases)
    print(f"Building banks at L={args.L}, H={args.H}, q={args.n_phases} "
          f"→ F_total = {F_total} filters per variant.")
    print(f"Normalization: {args.norm}, "
          f"residualize_modulated: {args.residualize_modulated}\n")

    # Load spectrum, resolve weights.
    data = _load_phase_ranking_data(args.env_spectrum)
    eigvals = data["eigenvalues"]
    if args.rank_by == "auto":
        if data["preferred_energy_field"] is not None:
            rank_by = "energy"
            weight_source = data["preferred_energy_field"]
            weights = data[weight_source]
        else:
            rank_by = "magnitude"; weight_source = "magnitude"; weights = None
    elif args.rank_by == "energy":
        if data["preferred_energy_field"] is None:
            raise SystemExit("--rank-by=energy needs energy fields in npz")
        rank_by = "energy"; weight_source = data["preferred_energy_field"]
        weights = data[weight_source]
    elif args.rank_by == "amplitude":
        if data["mode_amplitudes"] is None:
            raise SystemExit("--rank-by=amplitude needs mode_amplitudes")
        rank_by = "amplitude"; weight_source = "mode_amplitudes"
        weights = data["mode_amplitudes"]
    else:
        rank_by = "magnitude"; weight_source = "magnitude"; weights = None

    dt = float(np.load(args.env_spectrum, allow_pickle=True)["dt"])
    radial_top_H = get_spectral_filters(args.L, args.H, use_hankel_L=False)
    nms_hz = args.phase_nms_hz if (args.phase_nms_hz and args.phase_nms_hz > 0) else None

    # 1. default-large bank: F_total σ-weighted Hankel filters. This is the
    # natural-Frob baseline; we save it as a normalized FILE so we can
    # always reload it consistently. Then derive its Frob as the target.
    default_large = get_spectral_filters(args.L, F_total, use_hankel_L=False)
    target_frob = float(np.linalg.norm(default_large, ord="fro"))
    print(f"Default-large reference Frobenius norm: {target_frob:.6f}\n")

    # We always save default-large as `none` (no rescaling) — it IS the
    # reference. The other variants get the requested --norm applied.
    _save_bank(
        args.output_dir / "default_large.npz", default_large,
        label="default-large",
        normalization_mode="none", residualize_mod=False,
        F=F_total, H=F_total,
    )

    # 1b. default-large-scaled: scalar multiple to test "is the previous
    # win just from 2× scale at init?"
    if args.scale_up_default_by and args.scale_up_default_by != 1.0:
        scaled = default_large * float(args.scale_up_default_by)
        _save_bank(
            args.output_dir / "default_large_scaled.npz", scaled,
            label=f"default-large-scaled-{args.scale_up_default_by}x",
            normalization_mode="none", residualize_mod=False,
            scale_up=np.float64(args.scale_up_default_by),
            F=F_total, H=F_total,
        )

    # Common modulated-bank builder ----------------------------------------
    common_extra = dict(
        L=int(args.L), H=int(args.H), q=int(args.n_phases), F=int(F_total),
        source_spectrum_path=str(args.env_spectrum),
        gamma=np.float64(args.gamma),
    )

    def _build_and_save(
        name: str, *, phases: np.ndarray, label: str,
        score_mode: Optional[str] = None, **extra,
    ) -> None:
        if args.residualize_modulated:
            # Full-rank residualized bank: GS modulated, pad with extra
            # σ-weighted Hankel eigvecs to fill F_total.
            bank, build_info = build_residualized_full_rank_bank(
                L=args.L, H=args.H, phases=phases, F_total=F_total,
                use_hankel_L=False,
            )
            extra = {**extra,
                     "n_mod_accepted": np.int64(build_info["n_mod_accepted"]),
                     "n_pad": np.int64(build_info["n_pad"])}
        else:
            modulated = phase_modulate_filters(
                radial_top_H, phases, include_cos=True, include_sin=True
            )
            bank = np.concatenate([radial_top_H, modulated], axis=1)
            if bank.shape[1] < F_total:
                need = F_total - bank.shape[1]
                extra_pad = get_spectral_filters(
                    args.L, args.H + need, use_hankel_L=False
                )[:, args.H:]
                bank = np.concatenate([bank, extra_pad], axis=1)
        bank = normalize_bank(bank, mode=args.norm, target_frob=target_frob)
        _save_bank(
            args.output_dir / f"{name}.npz", bank,
            label=label,
            normalization_mode=args.norm,
            residualize_mod=args.residualize_modulated,
            phases=phases,
            **{**common_extra, **extra},
            **({"score_mode": np.array(score_mode, dtype="U64")}
               if score_mode is not None else {}),
        )

    # 2. uniform-grid (global, [θ_min, π)) ---------------------------------
    phases_unif = np.array(
        [(j + 1) * np.pi / (args.n_phases + 1) for j in range(args.n_phases)]
    )
    _build_and_save("uniform_grid", phases=phases_unif,
                    label="uniform-grid")

    # 3. random-phase (global, U(θ_min, π)) --------------------------------
    rng = np.random.default_rng(args.random_seed)
    phases_rand = rng.uniform(args.theta_min, np.pi, size=args.n_phases)
    _build_and_save("random_phase", phases=phases_rand,
                    label="random-phase",
                    random_seed=int(args.random_seed))

    # 4. band-uniform (band-matched) ---------------------------------------
    # Use the same min/max Hz that the DMD selector uses; if max_phase_hz
    # is None, take 1.1 × max chosen DMD frequency or 5 Hz, whichever larger.
    # First we need to select DMD phases to know the band.
    dmd_phases_e, dmd_mags_e = select_dmd_phases(
        eigvals, n_phases=args.n_phases, theta_min=args.theta_min,
        mode_weights=weights, rank_by=rank_by, gamma=args.gamma,
        score_mode="energy", radial_filters=radial_top_H,
        dt=dt, min_phase_hz=args.min_phase_hz, max_phase_hz=args.max_phase_hz,
        phase_nms_hz=nms_hz,
    )
    dmd_phases_er, dmd_mags_er = select_dmd_phases(
        eigvals, n_phases=args.n_phases, theta_min=args.theta_min,
        mode_weights=weights, rank_by=rank_by, gamma=args.gamma,
        score_mode="energy_residual", radial_filters=radial_top_H,
        dt=dt, min_phase_hz=args.min_phase_hz, max_phase_hz=args.max_phase_hz,
        phase_nms_hz=nms_hz,
    )
    band_lo_hz = float(args.min_phase_hz)
    if args.max_phase_hz is not None:
        band_hi_hz = float(args.max_phase_hz)
    else:
        # Cover both energy-selected and residual-selected phases.
        max_dmd_hz = 0.0
        for ph in (dmd_phases_e, dmd_phases_er):
            if len(ph) > 0:
                max_dmd_hz = max(max_dmd_hz, float(ph.max() / (2 * np.pi * dt)))
        band_hi_hz = max(5.0, 1.1 * max_dmd_hz)
    print(f"Band-matched baseline frequency band: "
          f"[{band_lo_hz:.3f}, {band_hi_hz:.3f}] Hz")

    band_lo_rad = 2 * np.pi * dt * band_lo_hz
    band_hi_rad = 2 * np.pi * dt * band_hi_hz

    # band-uniform: equally-spaced inside [band_lo_rad, band_hi_rad]
    phases_band_unif = np.linspace(band_lo_rad, band_hi_rad, args.n_phases + 2)[1:-1]
    _build_and_save("band_uniform", phases=phases_band_unif,
                    label="band-uniform",
                    band_lo_hz=np.float64(band_lo_hz),
                    band_hi_hz=np.float64(band_hi_hz))

    # 5. band-random (band-matched) ----------------------------------------
    rng2 = np.random.default_rng(args.random_seed)
    phases_band_rand = rng2.uniform(band_lo_rad, band_hi_rad, size=args.n_phases)
    _build_and_save("band_random", phases=phases_band_rand,
                    label="band-random",
                    random_seed=int(args.random_seed),
                    band_lo_hz=np.float64(band_lo_hz),
                    band_hi_hz=np.float64(band_hi_hz))

    # 6. dmd-phase / energy ------------------------------------------------
    _build_and_save("dmd_phase_energy", phases=dmd_phases_e,
                    label="dmd-phase-energy",
                    score_mode="energy",
                    weight_source=weight_source,
                    magnitudes=dmd_mags_e,
                    min_phase_hz=np.float64(args.min_phase_hz))

    # 7. dmd-phase / energy_residual --------------------------------------
    _build_and_save("dmd_phase_energy_residual", phases=dmd_phases_er,
                    label="dmd-phase-energy-residual",
                    score_mode="energy_residual",
                    weight_source=weight_source,
                    magnitudes=dmd_mags_er,
                    min_phase_hz=np.float64(args.min_phase_hz))

    # Sanity report: phase comparison and min pairwise gap on residual.
    print(f"\nPhase comparison (Hz, dt={dt}):")
    print(f"  uniform-grid : {phases_unif / (2*np.pi*dt)}")
    print(f"  random-phase : {phases_rand / (2*np.pi*dt)}")
    print(f"  band-uniform : {phases_band_unif / (2*np.pi*dt)}")
    print(f"  band-random  : {phases_band_rand / (2*np.pi*dt)}")
    print(f"  dmd-energy   : {dmd_phases_e / (2*np.pi*dt)}")
    print(f"  dmd-residual : {dmd_phases_er / (2*np.pi*dt)}")
    if len(dmd_phases_er) >= 2:
        gaps_hz = np.abs(np.subtract.outer(
            dmd_phases_er / (2*np.pi*dt), dmd_phases_er / (2*np.pi*dt),
        ))
        np.fill_diagonal(gaps_hz, np.inf)
        print(f"\n  dmd-residual min pairwise Hz gap: {float(gaps_hz.min()):.4f} "
              f"(NMS threshold = {args.phase_nms_hz} Hz)")


if __name__ == "__main__":
    main()
