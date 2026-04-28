"""Statistical helpers for RL evaluation.

Implements the ``rliable`` conventions (PLAN §15): IQM + percentile bootstrap
95% CI. Operates on either jax arrays or numpy arrays; returns plain Python
floats for I/O-friendly output (these functions are used outside jit).

References:
    Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical
    Precipice," NeurIPS 2021 (https://arxiv.org/abs/2108.13264).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Point estimates
# ---------------------------------------------------------------------------


def iqm(x: Sequence[float] | np.ndarray) -> float:
    """Interquartile mean: mean of the middle 50% of ``x``.

    Drops ``floor(n/4)`` elements from each end after sorting. Safe for n < 4
    (falls back to the mean of whatever remains; at n=0 returns NaN).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    x = np.sort(x)
    n = x.size
    q_low = n // 4
    q_high = n - n // 4
    if q_high <= q_low:
        return float(x.mean())
    return float(x[q_low:q_high].mean())


def sample_mean(x: Sequence[float] | np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    return float(x.mean())


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------


def bootstrap_ci(
    x: Sequence[float] | np.ndarray,
    *,
    fn: Callable[[np.ndarray], float] = iqm,
    n_bootstraps: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for ``fn(x)`` at level ``1 - alpha``.

    Args:
        x: 1-D sequence of per-episode or per-seed scores.
        fn: estimator applied to each bootstrap resample (defaults to ``iqm``).
        n_bootstraps: number of bootstrap resamples (default 2000).
        alpha: significance level; 0.05 -> 95% CI.
        seed: RNG seed for reproducibility.
    Returns:
        ``(point_estimate, ci_low, ci_high)`` as floats.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    n = x.size
    rng = np.random.default_rng(seed)
    # Vectorised resampling: (n_bootstraps, n) index matrix.
    idx = rng.integers(0, n, size=(n_bootstraps, n))
    samples = x[idx]

    # Fast path for ``iqm`` (avoid per-row Python call).
    if fn is iqm:
        sorted_samples = np.sort(samples, axis=1)
        q_low = n // 4
        q_high = n - n // 4
        if q_high <= q_low:
            estimates = sorted_samples.mean(axis=1)
        else:
            estimates = sorted_samples[:, q_low:q_high].mean(axis=1)
    elif fn is sample_mean or fn is np.mean:
        estimates = samples.mean(axis=1)
    else:
        estimates = np.array([fn(samples[i]) for i in range(n_bootstraps)])

    lo = float(np.percentile(estimates, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(estimates, 100.0 * (1.0 - alpha / 2.0)))
    return float(fn(x)), lo, hi


def iqm_with_ci(
    x, *, n_bootstraps: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Convenience: ``iqm`` + its bootstrap CI."""
    return bootstrap_ci(
        x, fn=iqm, n_bootstraps=n_bootstraps, alpha=alpha, seed=seed
    )


def mean_with_ci(
    x, *, n_bootstraps: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Convenience: mean + its bootstrap CI."""
    return bootstrap_ci(
        x, fn=sample_mean, n_bootstraps=n_bootstraps, alpha=alpha, seed=seed
    )


__all__ = [
    "iqm",
    "sample_mean",
    "bootstrap_ci",
    "iqm_with_ci",
    "mean_with_ci",
]
