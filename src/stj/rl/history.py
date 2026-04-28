"""K-step observation history buffer.

Design: shift-based buffer. The newest observation is always at index K-1;
older observations are at decreasing indices. Before the buffer fills, unused
positions hold zeros. On episode termination (``done=1``), the full buffer is
zeroed before the new episode's first observation is appended — so the first
step of a new episode sees a buffer of ``[0, ..., 0, new_obs]``.

This is simpler and less error-prone than a ring buffer with a write pointer:
indexing is always chronological by construction, so last-token readout is
uniform across the batch.

See PLAN.md §5.4.
"""
from __future__ import annotations

import flax
import jax
import jax.numpy as jnp


@flax.struct.dataclass
class HistoryState:
    buffer: jax.Array      # (num_envs, history_len, obs_dim), oldest at 0, newest at K-1
    step_count: jax.Array  # (num_envs,) int32 — number of valid obs in buffer, clamped to K


def init_history(num_envs: int, history_len: int, obs_dim: int) -> HistoryState:
    return HistoryState(
        buffer=jnp.zeros((num_envs, history_len, obs_dim), dtype=jnp.float32),
        step_count=jnp.zeros((num_envs,), dtype=jnp.int32),
    )


def history_step(
    hist: HistoryState, new_obs: jax.Array, done: jax.Array
) -> HistoryState:
    """Append ``new_obs`` to the history, resetting per-env on ``done``.

    Args:
        hist: current HistoryState.
        new_obs: (num_envs, obs_dim). Typically the observation AFTER the
            environment step (already post-normalization).
        done: (num_envs,) bool or 0/1. If True, the buffer for that env is
            zeroed before inserting ``new_obs``, because in Brax's
            ``training.wrap``, when ``done`` is raised, ``new_obs`` is
            already the initial observation of the next episode.
    Returns:
        Updated HistoryState with newest obs at index K-1.
    """
    new_obs = new_obs.astype(hist.buffer.dtype)
    done_f = done.astype(hist.buffer.dtype).reshape(-1, 1, 1)

    # Zero the buffer for envs that just finished an episode.
    buffer = hist.buffer * (1.0 - done_f)
    step_count = hist.step_count * (1 - done.astype(jnp.int32))

    # Shift left by one and append ``new_obs`` at the last position.
    # buffer: (N, K, D) -> drop index 0, keep 1..K-1, append new_obs at K-1.
    shifted = jnp.concatenate(
        [buffer[:, 1:, :], new_obs[:, None, :]], axis=1
    )
    new_step_count = jnp.minimum(step_count + 1, hist.buffer.shape[1])
    return HistoryState(buffer=shifted, step_count=new_step_count)


def history_seed(
    hist: HistoryState, initial_obs: jax.Array
) -> HistoryState:
    """Insert the very first observation (after ``env.reset``) into a fresh buffer.

    Equivalent to ``history_step`` with ``done=True`` — it zeros the buffer
    (already zero on init) and places ``initial_obs`` at index K-1.
    """
    done = jnp.ones((initial_obs.shape[0],), dtype=jnp.int32)
    return history_step(hist, initial_obs, done)


def reset_history_where_done(
    hist: HistoryState, done: jax.Array
) -> HistoryState:
    """Zero the history for envs where ``done`` is True, WITHOUT appending.

    Useful when the caller wants to reset history but handle obs insertion
    separately. Rarely needed — prefer ``history_step`` which bundles both.
    """
    done_f = done.astype(hist.buffer.dtype).reshape(-1, 1, 1)
    buffer = hist.buffer * (1.0 - done_f)
    step_count = hist.step_count * (1 - done.astype(jnp.int32))
    return HistoryState(buffer=buffer, step_count=step_count)
