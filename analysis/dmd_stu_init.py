#!/usr/bin/env python3
"""Phase-modulated DMD-STU init — the algorithmic centerpiece of ROADMAP §6
Phase 3.

For a stable LDS impulse response with eigenvalue λ = r·e^{iθ}, the relevant
filter (per the spectral-filtering theory of Agarwal et al. 2024) is

    μ_{r, θ}(t) = (1 − r) · r^{t−1} · e^{i θ · t}.

The radial part `(1 − r)·r^{t−1}` is what the standard STU Hankel filters
`{φ_h}_{h=1..H}` (eigenvectors of the LDS Hankel matrix Z, weighted by
σ_h^{1/4}) approximate. The phase part `e^{iθ·t}` must be supplied
separately.

This module constructs **phase-modulated wave filters**:

    Φ^cos_{h, θ_i}(t) = σ_h^{1/4} · φ_h(t) · cos(θ_i · t)
    Φ^sin_{h, θ_i}(t) = σ_h^{1/4} · φ_h(t) · sin(θ_i · t)

where the phases `{θ_i}` are the dominant DMD eigenvalue arguments measured
from the env (via `analysis/env_spectrum.py`). The Hankel filter `φ_h`
(already σ_h^{1/4}-weighted) handles decay; cos/sin handle oscillation.

The resulting filter bank has a much higher projection score on modes at
the chosen DMD phases than the standard Hankel-only bank, while preserving
coverage of decay-only modes (θ ≈ 0).

Usage:
    # Inspect what a phase-modulated bank would look like for an env:
    python analysis/dmd_stu_init.py --env-spectrum data/env_spectra/humanoid.npz \\
        --L 32 --H 16 --n-phases 4

    # Run the synthetic-LDS sanity test:
    python analysis/dmd_stu_init.py --self-test

REQUIRED ABLATIONS for the paper (parameter-count-matched):
    The DMD-STU bank has H + 2·H·q filters total — more than default STU's H.
    A speedup vs default-STU at the same H confounds the algorithm with the
    extra capacity. The fair-comparison ablations all use the SAME total
    filter count F = H·(1 + 2·q):
        - default STU at H_total = F (just more standard Hankel filters)
        - random-phase STU at the same H + (q × 2) phase pattern, but with
          phases sampled from Uniform[0, π] independent of the env
        - uniform-grid-phase STU with phases θ_p = p·π/(q+1)
        - learned-phase STU: phases are trainable parameters initialized
          from one of the above, optimized end-to-end via SGD
        - DMD-phase STU: phases from the env's DMD spectrum (THIS algorithm)
    The improvement claim is "DMD-informed phase initialization helps over
    these matched-capacity baselines on spectrally-matched transfer pairs."
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np


# =============================================================================
# Standard STU spectral filters (mirrors src/stj/models/stu.py for clarity
# and to allow numpy-only execution — the model code uses jax.numpy).
# =============================================================================

def get_hankel(seq_len: int, use_hankel_L: bool = False) -> np.ndarray:
    """Hankel matrix Z used by STU.

    Identical to ``src/stj/models/stu.py:get_hankel`` (Agarwal et al. 2024
    formulation). Default (``use_hankel_L=False``) is the
    ``2 / ((i+j)^3 - (i+j))`` matrix.
    """
    entries = np.arange(1, seq_len + 1, dtype=np.float64)
    i_plus_j = entries[:, None] + entries[None, :]
    if use_hankel_L:
        sign = np.power(-1.0, i_plus_j - 2.0) + 1.0
        denom = (i_plus_j + 3.0) * (i_plus_j - 1.0) * (i_plus_j + 1.0)
        return sign * (8.0 / denom)
    return 2.0 / (i_plus_j**3 - i_plus_j)


def get_spectral_filters(
    seq_len: int, num_eigh: int, use_hankel_L: bool = False
) -> np.ndarray:
    """Top-K Hankel-SVD spectral filters, weighted by σ_h^{1/4}.

    Output shape: (seq_len, num_eigh). Each column is a filter `φ_h(t)`
    already pre-multiplied by `σ_h^{1/4}`. Use ``--get-spectral-filters``
    interchangeably with ``stj.models.stu.get_spectral_filters``.
    """
    Z = get_hankel(seq_len, use_hankel_L=use_hankel_L)
    sigma, phi = np.linalg.eigh(Z)
    # eigh returns in ascending order; take last `num_eigh` for top-K.
    sigma = sigma[-num_eigh:]
    phi = phi[:, -num_eigh:]
    phi = phi * np.power(np.maximum(sigma, 1e-8), 0.25)
    return phi.astype(np.float64)


# =============================================================================
# DMD phase selection (from env DMD eigenvalues)
# =============================================================================

def _radial_residual_per_mode(
    mags_v: np.ndarray, args_v: np.ndarray, *,
    radial_filters: np.ndarray,
) -> np.ndarray:
    """For each mode (|λ|, arg(λ)), residual energy NOT covered by ``radial_filters``.

    Build the canonical decaying-oscillation impulse response for each mode
    (both cos and sin variants), project onto the column space of the
    radial bank, and return the average residual ``1 - ProjScore`` across
    the cos/sin pair.

    Args:
        mags_v:           (m,) per-mode |λ_i|.
        args_v:           (m,) per-mode arg(λ_i) in rad/step.
        radial_filters:   (L, H) standard σ^{1/4}-weighted Hankel SVD bank
            — the bank phase modulation is being added on top of.

    Returns:
        residuals:        (m,) ∈ [0, 1]. 1.0 = no overlap with radial bank;
            0.0 = fully covered by radial filters (so phase modulation adds
            nothing).
    """
    L = int(radial_filters.shape[0])
    out = np.empty(mags_v.shape, dtype=np.float64)
    for i in range(len(mags_v)):
        r = float(mags_v[i])
        theta = float(args_v[i])
        # Use a finite r for the impulse response even when DMD reported
        # |λ| ≥ 1 (numerical noise — we cap to <1 for L^2 finiteness).
        r_eff = min(r, 0.999)
        target_cos = lds_impulse_response(L, r_eff, theta, kind="cos")
        target_sin = lds_impulse_response(L, r_eff, theta, kind="sin")
        s_cos = filter_projection_score(radial_filters, target_cos)
        s_sin = filter_projection_score(radial_filters, target_sin)
        # Average ProjScore across cos/sin (basis-invariant mode coverage).
        coverage = 0.5 * (s_cos + s_sin)
        out[i] = float(np.clip(1.0 - coverage, 0.0, 1.0))
    return out


def select_dmd_phases(
    eigenvalues: np.ndarray,
    *,
    n_phases: int,
    theta_min: float = 1e-3,
    max_magnitude: float = 1.05,
    mode_weights: Optional[np.ndarray] = None,
    rank_by: str = "magnitude",
    gamma: float = 1.0,
    score_mode: str = "energy",
    radial_filters: Optional[np.ndarray] = None,
    dt: Optional[float] = None,
    min_phase_hz: Optional[float] = None,
    max_phase_hz: Optional[float] = None,
    phase_nms_hz: Optional[float] = None,
    phase_nms_rad: Optional[float] = None,
    return_diagnostics: bool = False,
) -> tuple:
    """Pick the top phases from DMD eigenvalues for filter modulation.

    Conjugate-pair de-duplication: real-valued snapshot data produces
    eigenvalues in conjugate pairs (λ, λ̄), with arg(λ̄) = -arg(λ). The
    cos/sin modulation pair already represents both signs (cos is even,
    sin is odd in θ), so we keep only strictly-positive phases. Modes with
    |arg(λ)| ≤ ``theta_min`` are excluded — they're decay-only and the
    standard radial Hankel filters already cover them.

    Unstable-mode filter: DMD on finite nonlinear data routinely produces
    apparent |λ| > 1 from numerical noise. We reject modes with
    |λ| > ``max_magnitude`` (default 1.05).

    Score modes
    -----------
    - ``"energy"`` (default): score = w × |λ|^γ. Picks energy-dominant
        modes regardless of whether the radial Hankel bank already covers
        them. Best for pure interpretation ("dominant skill spectrum").
    - ``"energy_residual"``: score = w × |λ|^γ × radial_residual, where
        ``radial_residual = 1 − ProjScore(radial_bank, μ_{r_i,θ_i})``.
        Picks modes that are both important AND poorly covered by the
        standard Hankel filters — i.e. modes where phase modulation
        actually adds capacity. This is the "useful phase-init spectrum"
        and is the recommended choice for constructing the DMD-phase
        STU init. Requires ``radial_filters``.

    Frequency band filter
    ---------------------
    When ``dt`` is provided, ``--min_phase_hz`` / ``--max_phase_hz`` reject
    modes whose frequency falls outside the band (in Hz). Useful for
    excluding the sub-Hz drift / posture modes that are typically already
    handled by the radial bank.

    Args:
        eigenvalues: 1-D complex array of DMD eigenvalues.
        n_phases: target number of phases (clipped to availability).
        theta_min: skip phases with |arg(λ)| ≤ this (rad/timestep).
        max_magnitude: reject modes with |λ| > this.
        mode_weights: per-mode weights. See ``rank_by``.
        rank_by: weight type. "magnitude" (no weights), "amplitude"
            (mode_amplitudes), "energy" (mode_energy_timeseries).
        gamma: exponent on |λ| in the score (default 1.0).
        score_mode: "energy" or "energy_residual" (see above).
        radial_filters: REQUIRED for ``score_mode="energy_residual"`` and
            for the diagnostic table. Pass ``get_spectral_filters(L, H)``.
        dt: timestep in seconds — required for Hz band filtering and for
            the Hz form of NMS.
        min_phase_hz, max_phase_hz: band [hz_min, hz_max]. ``None`` = open.
        phase_nms_hz: optional non-maximum-suppression on chosen phases —
            after sorting by score, skip a candidate if its frequency is
            within ``phase_nms_hz`` of any already-chosen phase. Prevents
            two near-duplicate eigenvalue arguments (e.g. a real conjugate
            pair where both halves passed cutoffs) from both consuming
            ``q``-budget on essentially the same modulation. Requires dt.
        phase_nms_rad: same idea, but in rad/step (no dt needed). If both
            ``phase_nms_hz`` and ``phase_nms_rad`` are given, the more
            restrictive (larger min-distance) wins.
        return_diagnostics: if True, return the per-mode diagnostic table
            in addition to the chosen phases.

    Returns:
        phases: (≤ n_phases,) selected θ_i, ordered by decreasing score.
        magnitudes: (≤ n_phases,) corresponding |λ_i|.
        (if return_diagnostics) diagnostics: dict with arrays:
            "freq_hz", "mag", "weight", "radial_proj", "radial_residual",
            "score", "selected_mask" — all shape (n_candidates,) AFTER
            theta_min + max_magnitude + band cutoff but BEFORE top-k.
    """
    eigvals = np.asarray(eigenvalues)
    if eigvals.ndim != 1:
        raise ValueError(f"eigenvalues must be 1-D; got shape {eigvals.shape}")
    if rank_by not in ("magnitude", "amplitude", "energy"):
        raise ValueError(f"Unknown rank_by={rank_by!r}")
    if score_mode not in ("energy", "energy_residual"):
        raise ValueError(f"Unknown score_mode={score_mode!r}")
    if score_mode == "energy_residual" and radial_filters is None:
        raise ValueError(
            "score_mode='energy_residual' requires radial_filters="
            "get_spectral_filters(L, num_eigh) to compute the residual."
        )
    if (min_phase_hz is not None or max_phase_hz is not None) and dt is None:
        raise ValueError(
            "min_phase_hz / max_phase_hz require dt (in seconds) to convert "
            "between rad/step and Hz. Pass dt from the spectrum npz."
        )

    # HARD FAIL on missing mode_weights. Silent fallback would cause
    # experiments that look like they test one ranking but actually test
    # another — exactly the failure mode we want to make impossible.
    if rank_by in ("amplitude", "energy") and mode_weights is None:
        raise ValueError(
            f"rank_by={rank_by!r} requires `mode_weights` to be provided. "
            f"For 'energy' pass mode_energy_timeseries; for 'amplitude' "
            f"pass mode_amplitudes (from compute_dmd[c]). "
            f"Or use rank_by='magnitude'."
        )

    mags = np.abs(eigvals).astype(np.float64)
    args = np.angle(eigvals).astype(np.float64)

    valid = (args > theta_min) & (mags <= max_magnitude)

    # Frequency band filter (in Hz). Convert θ ∈ rad/step to Hz via dt.
    if dt is not None:
        freqs_hz_all = args / (2.0 * np.pi * dt)
        if min_phase_hz is not None:
            valid &= (freqs_hz_all >= float(min_phase_hz))
        if max_phase_hz is not None:
            valid &= (freqs_hz_all <= float(max_phase_hz))

    if not valid.any():
        empty = (np.array([], dtype=np.float64), np.array([], dtype=np.float64))
        if return_diagnostics:
            return empty + ({}, )  # type: ignore
        return empty

    mags_v = mags[valid]
    args_v = args[valid]

    mag_factor = mags_v ** float(gamma) if gamma != 0.0 else np.ones_like(mags_v)

    # Compute the per-candidate weight from mode_weights.
    if rank_by == "magnitude":
        weight_v = np.ones_like(mags_v)
    else:
        mw = np.asarray(mode_weights)
        if len(mw) != len(eigvals):
            raise ValueError(
                f"mode_weights length {len(mw)} != eigenvalues length "
                f"{len(eigvals)}"
            )
        if np.iscomplexobj(mw):
            mw_real = np.abs(mw).astype(np.float64)
        else:
            mw_real = np.asarray(mw, dtype=np.float64)
            if (mw_real < 0).any():
                mw_real = np.abs(mw_real)
        weight_v = mw_real[valid]

    # Compute base score and (optionally) radial-residual factor.
    base = weight_v * mag_factor
    if score_mode == "energy_residual":
        radial_resid = _radial_residual_per_mode(
            mags_v, args_v, radial_filters=radial_filters,
        )
        radial_proj = 1.0 - radial_resid
        score = base * radial_resid
    else:
        # Diagnostic-only: still compute the residual if radial_filters is
        # given (so users can see the table even when scoring by energy).
        if radial_filters is not None:
            radial_resid = _radial_residual_per_mode(
                mags_v, args_v, radial_filters=radial_filters,
            )
            radial_proj = 1.0 - radial_resid
        else:
            radial_resid = np.full_like(mags_v, np.nan)
            radial_proj = np.full_like(mags_v, np.nan)
        score = base

    sort_idx = np.argsort(-score, kind="stable")
    n = min(int(n_phases), int(len(args_v)))

    # Resolve NMS distance (in rad/step). The more-restrictive of (hz_form,
    # rad_form) wins, in line with "be safer when both are given".
    nms_dthetas: list[float] = []
    if phase_nms_hz is not None:
        if dt is None:
            raise ValueError("phase_nms_hz requires dt to convert to rad/step.")
        nms_dthetas.append(2.0 * np.pi * dt * float(phase_nms_hz))
    if phase_nms_rad is not None:
        nms_dthetas.append(float(phase_nms_rad))
    delta_theta = max(nms_dthetas) if nms_dthetas else 0.0

    if delta_theta <= 0.0:
        chosen = sort_idx[:n].tolist()
    else:
        chosen = []
        for i in sort_idx:
            cand_theta = float(args_v[int(i)])
            if all(abs(cand_theta - float(args_v[j])) > delta_theta
                   for j in chosen):
                chosen.append(int(i))
            if len(chosen) >= n:
                break
        # If NMS depleted the candidate pool, leave whatever survived.
    chosen = np.asarray(chosen, dtype=np.int64)
    phases_chosen = args_v[chosen]
    mags_chosen = mags_v[chosen]

    if not return_diagnostics:
        return phases_chosen, mags_chosen

    selected_mask = np.zeros(len(args_v), dtype=bool)
    selected_mask[chosen] = True
    diag = {
        "rank_by": rank_by,
        "score_mode": score_mode,
        "gamma": float(gamma),
        "theta": args_v,                         # rad/step
        "freq_hz": (args_v / (2.0 * np.pi * dt)) if dt is not None else None,
        "mag": mags_v,
        "weight": weight_v,
        "weight_x_mag_gamma": base,
        "radial_proj": radial_proj,
        "radial_residual": radial_resid,
        "score": score,
        "selected_mask": selected_mask,
        "n_candidates": int(len(args_v)),
        "n_chosen": int(len(chosen)),
    }
    return phases_chosen, mags_chosen, diag


# =============================================================================
# Phase-modulated filter construction
# =============================================================================

def phase_modulate_filters(
    phi: np.ndarray,
    phases: np.ndarray,
    *,
    include_cos: bool = True,
    include_sin: bool = True,
) -> np.ndarray:
    """Build phase-modulated wave filters from radial Hankel filters.

    For each radial filter ``φ_h(t)`` and each phase ``θ_p`` from
    ``phases``, produce one or both of:

        Φ^cos_{h, p}(t) = φ_h(t) · cos(θ_p · t)
        Φ^sin_{h, p}(t) = φ_h(t) · sin(θ_p · t)

    Note that the σ_h^{1/4} weight is already baked into ``phi`` by
    ``get_spectral_filters``; we don't reapply it here.

    Args:
        phi: (L, H) — Hankel-SVD filters, already σ-weighted.
        phases: (P,) — phases θ_p in rad / timestep (typically from
            ``select_dmd_phases``).
        include_cos, include_sin: whether to include each variant. Both
            True (default) gives 2 filters per (h, p) pair.

    Returns:
        modulated: (L, H * P * V) where V ∈ {1, 2} is the number of
            variants. The flat output index for filter (h, p, variant) is
            ``h * P * V + p * V + variant``, with cos before sin.
    """
    if phi.ndim != 2:
        raise ValueError(f"phi must be 2-D (L, H); got shape {phi.shape}")
    L, H = phi.shape
    P = int(len(phases))
    n_variants = int(include_cos) + int(include_sin)

    if P == 0 or n_variants == 0:
        return np.zeros((L, 0), dtype=phi.dtype)

    t = np.arange(L, dtype=np.float64)            # (L,)
    angles = t[:, None] * np.asarray(phases)[None, :]  # (L, P)

    pieces: list[np.ndarray] = []
    if include_cos:
        cos_t = np.cos(angles)                       # (L, P)
        cos_filters = phi[:, :, None] * cos_t[:, None, :]  # (L, H, P)
        pieces.append(cos_filters)
    if include_sin:
        sin_t = np.sin(angles)                       # (L, P)
        sin_filters = phi[:, :, None] * sin_t[:, None, :]
        pieces.append(sin_filters)

    # Stack along a new "variant" axis last: (L, H, P, V).
    stacked = np.stack(pieces, axis=-1)               # (L, H, P, V)
    return stacked.reshape(L, H * P * n_variants).astype(phi.dtype)


def build_dmd_stu_filterbank(
    *,
    seq_len: int,
    num_eigh: int,
    eigenvalues: np.ndarray,
    n_phases: int,
    mode_weights: Optional[np.ndarray] = None,
    use_hankel_L: bool = False,
    include_radial: bool = True,
    include_cos: bool = True,
    include_sin: bool = True,
    theta_min: float = 1e-3,
    rank_by: str = "energy",
    gamma: float = 1.0,
    score_mode: str = "energy",
    dt: Optional[float] = None,
    min_phase_hz: Optional[float] = None,
    max_phase_hz: Optional[float] = None,
    phase_nms_hz: Optional[float] = None,
    phase_nms_rad: Optional[float] = None,
    return_diagnostics: bool = True,
) -> tuple[np.ndarray, dict]:
    """End-to-end: Hankel filters → DMD-phase selection → phase-modulated bank.

    Two named "spectra" the user picks between via ``score_mode``:

    - ``"energy"``: dominant skill spectrum. Score = w × |λ|^γ. Picks
        modes with the most variance in the data, regardless of whether
        the radial Hankel bank already covers them. Best for *interpreting*
        the env's modal structure.

    - ``"energy_residual"``: useful phase-init spectrum. Score = w × |λ|^γ ×
        radial_residual, where radial_residual = 1 − ProjScore(radial_bank,
        μ_{r_i, θ_i}). Picks modes that are both dominant AND poorly
        covered by the standard Hankel filters — exactly what phase
        modulation should add. Recommended for the DMD-phase STU init.

    The Hz band filter ``[min_phase_hz, max_phase_hz]`` (requires ``dt``)
    further excludes drift / ultra-slow modes that the radial bank handles
    trivially, useful when you want a clean separation.

    Args:
        seq_len, num_eigh, use_hankel_L: as in ``get_spectral_filters``.
        eigenvalues: complex DMD eigenvalues from ``compute_dmd[c]``.
        n_phases: how many DMD phases to use.
        mode_weights: real or complex per-mode weights, shape
            ``(len(eigenvalues),)``. REQUIRED when ``rank_by != "magnitude"``.
            For ``rank_by="energy"`` pass ``mode_energy_timeseries``;
            for ``rank_by="amplitude"`` pass ``mode_amplitudes``.
        rank_by: "energy" (default), "amplitude", or "magnitude".
        gamma: exponent on |λ|.
        score_mode: "energy" (default) or "energy_residual" (see above).
        dt, min_phase_hz, max_phase_hz: optional Hz-band filter.
        include_radial: keep original Hankel filters — recommended.
        include_cos, include_sin: whether to include each modulation variant.
        theta_min: see ``select_dmd_phases``.

    Returns:
        bank: (seq_len, F) where F is the total number of filters.
        info: dict with diagnostic info (chosen phases, magnitudes,
            sub-bank breakdown, gamma, rank_by, score_mode, and the full
            per-mode diagnostic table when return_diagnostics=True).
    """
    phi = get_spectral_filters(seq_len, num_eigh, use_hankel_L=use_hankel_L)
    sel = select_dmd_phases(
        eigenvalues, n_phases=n_phases, theta_min=theta_min,
        mode_weights=mode_weights, rank_by=rank_by, gamma=gamma,
        score_mode=score_mode,
        radial_filters=phi if (
            score_mode == "energy_residual" or return_diagnostics
        ) else None,
        dt=dt, min_phase_hz=min_phase_hz, max_phase_hz=max_phase_hz,
        phase_nms_hz=phase_nms_hz, phase_nms_rad=phase_nms_rad,
        return_diagnostics=return_diagnostics,
    )
    if return_diagnostics:
        phases, mags, diag = sel
    else:
        phases, mags = sel
        diag = None
    modulated = phase_modulate_filters(
        phi, phases, include_cos=include_cos, include_sin=include_sin
    )

    sub_banks: list[np.ndarray] = []
    if include_radial:
        sub_banks.append(phi)
    if modulated.shape[1] > 0:
        sub_banks.append(modulated)
    bank = (
        np.concatenate(sub_banks, axis=1)
        if sub_banks
        else np.zeros((seq_len, 0))
    )

    n_variants = int(include_cos) + int(include_sin)
    info = {
        "L": seq_len,
        "H": num_eigh,
        "n_phases_used": int(len(phases)),
        "phases": phases,
        "magnitudes": mags,
        "n_variants": n_variants,
        "n_radial_filters": phi.shape[1] if include_radial else 0,
        "n_modulated_filters": modulated.shape[1],
        "n_total_filters": bank.shape[1],
        "rank_by": rank_by,
        "gamma": float(gamma),
        "score_mode": score_mode,
        "min_phase_hz": min_phase_hz,
        "max_phase_hz": max_phase_hz,
        "diagnostics": diag,
    }
    return bank, info


# =============================================================================
# Filter projection score G_STU(λ): how well a filter bank captures a mode
# =============================================================================

def filter_projection_score(filters: np.ndarray, target: np.ndarray) -> float:
    """Score in [0, 1] for how much energy of ``target`` lies in span(filters).

    Computes ``||P_F target||² / ||target||²`` where ``P_F`` is orthogonal
    projection onto the column space of ``filters``. Implemented via QR.

    Args:
        filters: (L, F) — column vectors of length L (real).
        target: (L,) — real target signal.

    Returns:
        Score ∈ [0, 1]. 1 means the target lies entirely in the span of
        the filter bank; 0 means orthogonal.
    """
    if filters.ndim != 2 or target.ndim != 1:
        raise ValueError(
            f"Expected filters (L, F) and target (L,); got {filters.shape}, "
            f"{target.shape}"
        )
    if filters.shape[0] != target.shape[0]:
        raise ValueError(
            f"L mismatch: filters {filters.shape[0]}, target {target.shape[0]}"
        )
    if filters.shape[1] == 0:
        return 0.0

    # QR for an orthonormal basis Q ∈ R^{L × F'} of col-space(filters).
    Q, _ = np.linalg.qr(filters)
    # Project: P target = Q (Q^T target).
    coeffs = Q.T @ target
    proj = Q @ coeffs
    target_norm_sq = float(np.dot(target, target))
    proj_norm_sq = float(np.dot(proj, proj))
    if target_norm_sq < 1e-12:
        return 0.0
    return min(1.0, proj_norm_sq / target_norm_sq)


def lds_impulse_response(
    L: int, r: float, theta: float, *, kind: str = "cos"
) -> np.ndarray:
    """Decaying-oscillation impulse response μ_{r, θ}(t) = (1−r)·r^t·{cos|sin}(θ·t).

    Convention: t = 0, 1, ..., L-1. (Some references use t-1 in the
    exponent; either works for projection-score testing.)
    """
    t = np.arange(L, dtype=np.float64)
    radial = (1.0 - r) * np.power(r, t)
    if kind == "cos":
        return radial * np.cos(theta * t)
    if kind == "sin":
        return radial * np.sin(theta * t)
    raise ValueError(f"Unknown kind={kind!r}; use 'cos' or 'sin'")


# =============================================================================
# Self-test: validate phase modulation specificity on synthetic LDS
# =============================================================================

def self_test(L: int = 256, H: int = 4, verbose: bool = True) -> dict:
    """Synthetic-LDS sanity test for phase modulation.

    Constructs Hankel filters with H << L (so the filter bank does NOT
    trivially span all of R^L — required for the projection-score metric
    to be informative), then phase-modulates with one chosen phase
    θ_match. For decaying-oscillation test signals at various phases,
    verifies:

      1. Standard Hankel-only bank captures decay-only modes well (high
         score at θ ≈ 0), but coverage drops as θ grows.
      2. Phase-modulated bank with phase θ_match dramatically improves
         the score *at θ_match* relative to other phases (specificity).
      3. Specificity ratio (matched/avg-unmatched) ≥ 1.5×.

    The test uses L=256 and H=4 by default so the radial-only bank has
    just 4 filters in a 256-dim signal space, making the projection score
    a meaningful proxy for "filter-bank coverage of the target mode."
    """
    theta_match = 1.5  # rad/step — pick a frequency where Hankel coverage drops
    r = 0.95           # near-stable mode (must be < 1 for L^2 finiteness)

    # Standard Hankel filters (radial only). H << L ensures non-trivial.
    phi = get_spectral_filters(L, H)

    # Phase-modulated bank using ONE phase = theta_match.
    # Total filters: H radial + H * 1 * 2 = 3*H = 12 (still << L = 256).
    # Use rank_by='magnitude' here: synthetic eigenvalue has no associated
    # mode_weights, and there is only one mode anyway, so |λ|^1 ranking is
    # the natural fallback.
    eigvals_for_match = np.array([r * np.exp(1j * theta_match)])
    bank_dmd, info = build_dmd_stu_filterbank(
        seq_len=L, num_eigh=H,
        eigenvalues=eigvals_for_match,
        n_phases=1,
        rank_by="magnitude",
        include_radial=True,
        include_cos=True, include_sin=True,
    )

    # Test signals at a sweep of phases.
    test_thetas = np.array([0.0, 0.1, 0.5, 1.0, theta_match, 2.0, 2.5])
    results = []
    for theta in test_thetas:
        target_cos = lds_impulse_response(L, r, theta, kind="cos")
        target_sin = lds_impulse_response(L, r, theta, kind="sin")
        s_hankel = filter_projection_score(phi, target_cos)
        s_dmdstu_cos = filter_projection_score(bank_dmd, target_cos)
        s_dmdstu_sin = filter_projection_score(bank_dmd, target_sin)
        results.append(
            {
                "theta": float(theta),
                "hankel_score_cos": s_hankel,
                "dmdstu_score_cos": s_dmdstu_cos,
                "dmdstu_score_sin": s_dmdstu_sin,
                "matched": bool(abs(theta - theta_match) < 1e-6),
            }
        )

    if verbose:
        print(f"\nSelf-test: phase modulation at θ_match = {theta_match} rad/step, r = {r}")
        print(f"  Hankel filters: {phi.shape}, DMD-STU bank: {bank_dmd.shape}")
        print(f"  Phases used: {info['phases']}, magnitudes: {info['magnitudes']}")
        print(f"  Total filter count: {info['n_total_filters']} "
              f"(radial={info['n_radial_filters']}, "
              f"modulated={info['n_modulated_filters']}) — "
              f"<< L = {L}, so projection scores are informative.")
        print()
        print(f"  {'θ':>8} {'matched':>9} {'Hankel(cos)':>12} {'DMDSTU(cos)':>13} {'DMDSTU(sin)':>13}")
        for r_dict in results:
            mark = "  ←" if r_dict["matched"] else ""
            print(
                f"  {r_dict['theta']:>8.3f} {str(r_dict['matched']):>9s} "
                f"{r_dict['hankel_score_cos']:>12.4f} "
                f"{r_dict['dmdstu_score_cos']:>13.4f} "
                f"{r_dict['dmdstu_score_sin']:>13.4f}{mark}"
            )

        matched_score = next(
            r["dmdstu_score_cos"] for r in results if r["matched"]
        )
        unmatched_oscillatory = [
            r["dmdstu_score_cos"] for r in results
            if not r["matched"] and r["theta"] > 0.5
        ]
        if unmatched_oscillatory:
            avg_unmatched = float(np.mean(unmatched_oscillatory))
            ratio = matched_score / max(avg_unmatched, 1e-6)
            print(
                f"\n  matched θ score:   {matched_score:.4f}\n"
                f"  avg unmatched θ:   {avg_unmatched:.4f}\n"
                f"  specificity:       {ratio:.2f}× "
                f"({'PASS' if ratio >= 1.5 else 'FAIL'} at 1.5× threshold)"
            )

        # Also check the "Hankel can't keep up at high θ" qualitative claim:
        # Hankel score at θ=0 should be much higher than at θ=2.5.
        h_low = next(r["hankel_score_cos"] for r in results if r["theta"] == 0.0)
        h_high = next(r["hankel_score_cos"] for r in results if r["theta"] == 2.5)
        print(
            f"\n  Hankel coverage check:\n"
            f"    score at θ=0.0:    {h_low:.4f}\n"
            f"    score at θ=2.5:    {h_high:.4f}\n"
            f"    drop ratio:        {h_low / max(h_high, 1e-6):.2f}× "
            f"({'OK' if h_low > 1.5 * h_high else 'WEAK'} — radial filters "
            f"degrade at high θ as expected)"
        )

    return {"theta_match": theta_match, "r": r, "results": results, "info": info}


# =============================================================================
# CLI
# =============================================================================

def _load_phase_ranking_data(path: Path) -> dict:
    """Load eigenvalues + every phase-ranking weight available in the npz.

    Returned dict keys:
        - "eigenvalues":             (r,) complex (always present).
        - "mode_energy_timeseries":  (r,) real, or None.
            Scale-aware time-integrated; ||Φ_i||² · Σ_t |z_i(t)|².
            This is the recommended energy weight.
        - "mode_energy":             (r,) real, or None.
            IC-based legacy energy (used as fallback).
        - "mode_amplitudes":         (r,) complex, or None.
            DMD mode amplitudes for ``rank_by="amplitude"``.
        - "preferred_energy_field":  one of "mode_energy_timeseries",
            "mode_energy", or None — which energy weight to pick if rank_by
            is energy or auto.

    main() uses the dict to pick the right weight for the requested rank_by,
    and HARD-FAILS if the requested weight is missing (no silent fallback).
    """
    d = np.load(path, allow_pickle=True)
    if "eigenvalues" not in d.files:
        raise KeyError(
            f"{path} does not contain 'eigenvalues'. Expected an output "
            f"from analysis/env_spectrum.py."
        )
    eigvals = np.asarray(d["eigenvalues"])

    mode_energy_ts = (
        np.asarray(d["mode_energy_timeseries"])
        if "mode_energy_timeseries" in d.files else None
    )
    mode_energy = (
        np.asarray(d["mode_energy"]) if "mode_energy" in d.files else None
    )
    mode_amps = (
        np.asarray(d["mode_amplitudes"]) if "mode_amplitudes" in d.files else None
    )

    if mode_energy_ts is not None:
        preferred = "mode_energy_timeseries"
    elif mode_energy is not None:
        preferred = "mode_energy"
    else:
        preferred = None

    return {
        "eigenvalues": eigvals,
        "mode_energy_timeseries": mode_energy_ts,
        "mode_energy": mode_energy,
        "mode_amplitudes": mode_amps,
        "preferred_energy_field": preferred,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--env-spectrum", type=Path, default=None,
        help="Path to env-spectrum .npz from analysis/env_spectrum.py.",
    )
    p.add_argument(
        "--L", type=int, default=32,
        help="Filter length (matches STU's max_sequence_length / history_len).",
    )
    p.add_argument(
        "--H", type=int, default=16,
        help="Number of standard Hankel filters (matches stu_num_eigh).",
    )
    p.add_argument(
        "--n-phases", type=int, default=4,
        help="Number of DMD phases to use for modulation.",
    )
    p.add_argument(
        "--rank-by", default="auto",
        choices=("auto", "energy", "amplitude", "magnitude"),
        help="How to rank candidate phases. 'auto' (default) prefers "
             "mode_energy_timeseries → mode_energy → magnitude. "
             "'energy' uses mode_energy_timeseries (or mode_energy) — "
             "REQUIRES that field in the npz. "
             "'amplitude' uses mode_amplitudes — REQUIRES that field. "
             "'magnitude' uses |λ| only. "
             "Final score is weight × |λ|^gamma (see --gamma).",
    )
    p.add_argument(
        "--gamma", type=float, default=1.0,
        help="Exponent on |λ| in the phase score weight × |λ|^gamma. "
             "gamma=0 → score by mode_weights only; gamma=1 (default) → "
             "weight × |λ|; gamma>1 emphasizes near-unit-circle modes more.",
    )
    p.add_argument(
        "--score-mode", default="energy_residual",
        choices=("energy", "energy_residual"),
        help="'energy' (dominant skill spectrum): score = w·|λ|^γ. "
             "'energy_residual' (DEFAULT, useful phase-init spectrum): "
             "score = w·|λ|^γ · radial_residual where radial_residual = "
             "1 − ProjScore(radial_bank, μ_{r,θ}). The latter excludes "
             "modes the standard Hankel filters already cover, which is "
             "the right criterion for choosing DMD phases for STU init.",
    )
    p.add_argument(
        "--min-phase-hz", type=float, default=None,
        help="Reject candidate modes whose frequency is below this (Hz). "
             "Useful for excluding sub-Hz drift / posture modes that are "
             "trivially handled by radial Hankel filters. Requires dt in "
             "the spectrum npz (always present from env_spectrum.py).",
    )
    p.add_argument(
        "--max-phase-hz", type=float, default=None,
        help="Reject candidate modes whose frequency is above this (Hz). "
             "Useful for capping at the Nyquist or excluding observation-"
             "level high-freq noise.",
    )
    p.add_argument(
        "--phase-nms-hz", type=float, default=None,
        help="Non-maximum suppression on chosen phases (Hz). After ranking, "
             "skip a candidate whose frequency is within this of any "
             "already-chosen phase. Prevents two near-duplicate eigenvalue "
             "arguments from both consuming q-budget on essentially the "
             "same modulation. 0.1 Hz is a reasonable default.",
    )
    p.add_argument(
        "--show-mode-table", action="store_true",
        help="Print the per-mode diagnostic table (freq, |λ|, weight, "
             "radial_proj, radial_residual, score, selected). Useful for "
             "verifying that the selector is picking modes that are both "
             "important and not already covered.",
    )
    p.add_argument(
        "--use-hankel-L", action="store_true",
        help="Use the alternative Hankel-L matrix (Agarwal et al. 2024 §3).",
    )
    p.add_argument(
        "--no-radial", action="store_true",
        help="Exclude original radial Hankel filters from the output bank.",
    )
    p.add_argument("--no-cos", action="store_true",
                   help="Exclude cos-modulated filters.")
    p.add_argument("--no-sin", action="store_true",
                   help="Exclude sin-modulated filters.")
    p.add_argument(
        "--output", type=Path, default=None,
        help="If set, save the filter bank as .npz to this path.",
    )
    p.add_argument(
        "--self-test", action="store_true",
        help="Run the synthetic-LDS sanity test and exit.",
    )
    args = p.parse_args()

    if args.self_test:
        # Use the self-test's own carefully-chosen L=256, H=4 (so the bank
        # is much smaller than the signal dimension and projection-score
        # coverage is meaningful). CLI L/H are ignored here.
        self_test()
        return

    if args.env_spectrum is None:
        raise SystemExit(
            "Need --env-spectrum (path to env-spectrum .npz). Or run "
            "--self-test to verify the algorithm without env data."
        )

    data = _load_phase_ranking_data(args.env_spectrum)
    eigvals = data["eigenvalues"]
    print(f"Loaded {len(eigvals)} DMD eigenvalues from {args.env_spectrum}.")
    available = []
    if data["mode_energy_timeseries"] is not None:
        available.append("mode_energy_timeseries")
    if data["mode_energy"] is not None:
        available.append("mode_energy")
    if data["mode_amplitudes"] is not None:
        available.append("mode_amplitudes")
    print(f"  npz fields available for ranking: "
          f"{available if available else '[none — only |λ|]'}")

    # Resolve rank_by + the specific weight source. 'auto' picks the best
    # available energy field; explicit choices HARD-FAIL when required
    # fields are missing (no silent fallback).
    if args.rank_by == "auto":
        if data["preferred_energy_field"] is not None:
            rank_by = "energy"
            weights = data[data["preferred_energy_field"]]
            weight_source = data["preferred_energy_field"]
        else:
            rank_by = "magnitude"
            weights = None
            weight_source = "magnitude"
    elif args.rank_by == "energy":
        if data["preferred_energy_field"] is None:
            raise SystemExit(
                f"--rank-by=energy requires 'mode_energy_timeseries' or "
                f"'mode_energy' in {args.env_spectrum}. Re-generate the "
                f"spectrum with the current env_spectrum.py, or use "
                f"--rank-by=magnitude."
            )
        rank_by = "energy"
        weight_source = data["preferred_energy_field"]
        weights = data[weight_source]
    elif args.rank_by == "amplitude":
        if data["mode_amplitudes"] is None:
            raise SystemExit(
                f"--rank-by=amplitude requires 'mode_amplitudes' in "
                f"{args.env_spectrum}. Re-generate the spectrum with the "
                f"current env_spectrum.py, or use --rank-by=energy / "
                f"--rank-by=magnitude."
            )
        rank_by = "amplitude"
        weight_source = "mode_amplitudes"
        weights = data["mode_amplitudes"]
    else:  # "magnitude"
        rank_by = "magnitude"
        weight_source = "magnitude"
        weights = None

    # Get dt for Hz conversion (always present in env_spectrum.py output).
    spec_npz = np.load(args.env_spectrum, allow_pickle=True)
    dt = float(spec_npz["dt"]) if "dt" in spec_npz.files else None

    print(f"  rank_by={rank_by}, gamma={args.gamma}, weight source={weight_source}")
    print(f"  score_mode={args.score_mode} "
          f"(useful-phase-init when 'energy_residual')")
    if args.score_mode == "energy_residual":
        print(f"  phase score = (weight) × |λ|^{args.gamma} × radial_residual")
    else:
        print(f"  phase score = (weight) × |λ|^{args.gamma}")
    if args.min_phase_hz is not None or args.max_phase_hz is not None:
        lo = args.min_phase_hz if args.min_phase_hz is not None else 0.0
        hi = args.max_phase_hz if args.max_phase_hz is not None else float("inf")
        print(f"  Hz band filter: [{lo:.3f}, {hi:.3f}] Hz")

    bank, info = build_dmd_stu_filterbank(
        seq_len=args.L, num_eigh=args.H,
        eigenvalues=eigvals,
        mode_weights=weights,
        n_phases=args.n_phases,
        rank_by=rank_by,
        gamma=args.gamma,
        score_mode=args.score_mode,
        dt=dt,
        min_phase_hz=args.min_phase_hz,
        max_phase_hz=args.max_phase_hz,
        phase_nms_hz=args.phase_nms_hz,
        return_diagnostics=True,
        use_hankel_L=args.use_hankel_L,
        include_radial=not args.no_radial,
        include_cos=not args.no_cos,
        include_sin=not args.no_sin,
    )
    print(f"\nDMD-STU filter bank built:")
    print(f"  L (filter length):  {info['L']}")
    print(f"  H (Hankel filters): {info['H']}")
    print(f"  phases used:        {info['n_phases_used']}")
    print(f"  variants per phase: {info['n_variants']} (cos+sin)")
    print(f"  radial filters:     {info['n_radial_filters']}")
    print(f"  modulated filters:  {info['n_modulated_filters']}")
    print(f"  total filters:      {info['n_total_filters']}")
    print(f"  output bank shape:  {bank.shape}")
    if info["n_phases_used"] > 0:
        if dt is not None:
            freqs_hz = info["phases"] / (2.0 * np.pi * dt)
            print(f"\n  selected phases (rad/step):  {info['phases']}")
            print(f"  selected freqs  (Hz, dt={dt:.4f}): {freqs_hz}")
            print(f"  mode magnitudes |λ|:         {info['magnitudes']}")
        else:
            print(f"\n  selected phases (rad/step):  {info['phases']}")
            print(f"  mode magnitudes |λ|:         {info['magnitudes']}")

    # Per-mode diagnostic table: shows ALL candidates that passed the
    # theta_min/max_magnitude/Hz-band cutoffs, and which were selected.
    if args.show_mode_table and info.get("diagnostics"):
        diag = info["diagnostics"]
        print(f"\n  Per-mode diagnostic table "
              f"({diag['n_candidates']} candidates, "
              f"{diag['n_chosen']} selected):")
        if diag.get("freq_hz") is not None:
            hdr = f"  {'sel':>3} {'freq_Hz':>10} {'|λ|':>8} {'weight':>12} " \
                  f"{'rad_proj':>10} {'rad_resid':>10} {'score':>14}"
        else:
            hdr = f"  {'sel':>3} {'θ_rad':>10} {'|λ|':>8} {'weight':>12} " \
                  f"{'rad_proj':>10} {'rad_resid':>10} {'score':>14}"
        print(hdr)
        # Sort rows by score descending.
        order = np.argsort(-diag["score"])
        x = diag.get("freq_hz") if diag.get("freq_hz") is not None else diag["theta"]
        for i in order:
            mark = " *" if diag["selected_mask"][i] else "  "
            rp = diag["radial_proj"][i]
            rr = diag["radial_residual"][i]
            rp_str = f"{rp:>10.4f}" if not np.isnan(rp) else f"{'n/a':>10}"
            rr_str = f"{rr:>10.4f}" if not np.isnan(rr) else f"{'n/a':>10}"
            print(
                f"  {mark:>3} {x[i]:>10.4f} {diag['mag'][i]:>8.4f} "
                f"{diag['weight'][i]:>12.4e} {rp_str} {rr_str} "
                f"{diag['score'][i]:>14.6e}"
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.output,
            bank=bank,
            phases=info["phases"],
            magnitudes=info["magnitudes"],
            L=np.int64(info["L"]),
            H=np.int64(info["H"]),
            n_radial=np.int64(info["n_radial_filters"]),
            n_modulated=np.int64(info["n_modulated_filters"]),
            n_variants=np.int64(info["n_variants"]),
            rank_by=np.array(info["rank_by"]),
            gamma=np.float64(info["gamma"]),
            score_mode=np.array(info["score_mode"]),
            min_phase_hz=np.array(
                info["min_phase_hz"] if info["min_phase_hz"] is not None
                else "none"
            ),
            max_phase_hz=np.array(
                info["max_phase_hz"] if info["max_phase_hz"] is not None
                else "none"
            ),
            weight_source=np.array(weight_source),
            source_spectrum_path=np.array(str(args.env_spectrum)),
            include_radial=np.array(not args.no_radial),
            include_cos=np.array(not args.no_cos),
            include_sin=np.array(not args.no_sin),
            use_hankel_L=np.array(args.use_hankel_L),
        )
        print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
