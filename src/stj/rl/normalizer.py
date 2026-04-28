"""Running-statistics observation normalization.

Welford's parallel online algorithm; JAX-pytree-friendly via ``flax.struct``.
Identity fallback while ``count < 3`` to avoid division-by-near-zero at the
cold start.

Analog of ``brax.training.acme.running_statistics`` but small enough to own
and jit-transparent (no Python state).
"""
from __future__ import annotations

import flax
import jax
import jax.numpy as jnp


@flax.struct.dataclass
class RunningStats:
    count: jax.Array       # scalar (float32) — total samples seen
    mean: jax.Array        # (obs_dim,) float32
    m2: jax.Array          # (obs_dim,) float32 — sum of squared deviations

    @property
    def var(self) -> jax.Array:
        return self.m2 / jnp.maximum(self.count, 1.0)

    @property
    def std(self) -> jax.Array:
        return jnp.sqrt(self.var + 1e-6)


def init_stats(obs_dim: int) -> RunningStats:
    return RunningStats(
        count=jnp.zeros((), dtype=jnp.float32),
        mean=jnp.zeros((obs_dim,), dtype=jnp.float32),
        m2=jnp.zeros((obs_dim,), dtype=jnp.float32),
    )


def update_stats(stats: RunningStats, batch: jax.Array) -> RunningStats:
    """Chan/Welford parallel update.

    Args:
        stats: current RunningStats.
        batch: (..., obs_dim) array. Leading axes are flattened internally.
    Returns:
        Updated RunningStats.
    """
    batch_flat = batch.reshape(-1, batch.shape[-1]).astype(jnp.float32)
    batch_count = jnp.asarray(batch_flat.shape[0], dtype=jnp.float32)

    batch_mean = batch_flat.mean(axis=0)
    batch_m2 = jnp.square(batch_flat - batch_mean).sum(axis=0)

    new_count = stats.count + batch_count
    denom = jnp.maximum(new_count, 1.0)
    delta = batch_mean - stats.mean
    new_mean = stats.mean + delta * (batch_count / denom)
    new_m2 = (
        stats.m2
        + batch_m2
        + jnp.square(delta) * stats.count * batch_count / denom
    )
    return RunningStats(count=new_count, mean=new_mean, m2=new_m2)


def normalize(
    stats: RunningStats, obs: jax.Array, *, clip: float = 10.0
) -> jax.Array:
    """Normalize ``obs`` using ``stats`` and clip to ``[-clip, clip]``.

    Until ``count > 2``, passes obs through (identity + clip) to avoid
    dividing by noise in the first training steps.
    """
    var = stats.m2 / jnp.maximum(stats.count, 1.0)
    std = jnp.sqrt(var + 1e-6)

    warm = stats.count > 2
    mean = jnp.where(warm, stats.mean, jnp.zeros_like(stats.mean))
    std = jnp.where(warm, std, jnp.ones_like(std))

    normed = (obs.astype(jnp.float32) - mean) / std
    return jnp.clip(normed, -clip, clip).astype(obs.dtype)
