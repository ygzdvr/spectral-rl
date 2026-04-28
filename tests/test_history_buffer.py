"""Shift semantics, done-reset, step-count bookkeeping for ``stj.rl.history``."""
from __future__ import annotations

import jax.numpy as jnp

from stj.rl import history_seed, history_step, init_history


def test_init_history_shapes_and_zero():
    h = init_history(num_envs=4, history_len=8, obs_dim=5)
    assert h.buffer.shape == (4, 8, 5)
    assert bool(jnp.all(h.buffer == 0.0))
    assert h.step_count.shape == (4,)
    assert bool(jnp.all(h.step_count == 0))
    assert h.step_count.dtype == jnp.int32


def test_history_seed_places_obs_at_last_position():
    h = init_history(4, 8, 5)
    obs = jnp.ones((4, 5)) * 3.0
    h = history_seed(h, obs)
    assert bool(jnp.all(h.buffer[:, -1, :] == 3.0))
    assert bool(jnp.all(h.buffer[:, :-1, :] == 0.0))
    assert bool(jnp.all(h.step_count == 1))


def test_history_step_shifts_left_and_appends_at_end():
    h = init_history(4, 8, 5)
    obs0 = jnp.ones((4, 5)) * 1.0
    h = history_seed(h, obs0)

    obs1 = jnp.ones((4, 5)) * 2.0
    done = jnp.zeros((4,), dtype=jnp.int32)
    h2 = history_step(h, obs1, done)

    # Newest obs at K-1, previous obs at K-2.
    assert bool(jnp.all(h2.buffer[:, -1, :] == 2.0))
    assert bool(jnp.all(h2.buffer[:, -2, :] == 1.0))
    assert bool(jnp.all(h2.buffer[:, :-2, :] == 0.0))
    # step_count incremented.
    assert bool(jnp.all(h2.step_count == 2))


def test_history_step_zeroes_buffer_on_done_before_appending():
    """On done=1, buffer is zeroed and ``new_obs`` becomes the initial frame."""
    h = init_history(4, 8, 5)
    h = history_seed(h, jnp.ones((4, 5)))  # buffer[:, -1] == 1

    # Advance once more so non-done envs have 2 valid frames.
    h = history_step(h, jnp.ones((4, 5)) * 2.0, jnp.zeros((4,), dtype=jnp.int32))

    obs2 = jnp.ones((4, 5)) * 3.0
    done = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    h3 = history_step(h, obs2, done)

    # Env 0 (done=0): shifted, three valid obs (1, 2, 3), step_count==3.
    assert bool(jnp.all(h3.buffer[0, -3, :] == 1.0))
    assert bool(jnp.all(h3.buffer[0, -2, :] == 2.0))
    assert bool(jnp.all(h3.buffer[0, -1, :] == 3.0))
    assert int(h3.step_count[0]) == 3

    # Env 1 (done=1): buffer zeroed then new obs at K-1, step_count reset to 1.
    assert bool(jnp.all(h3.buffer[1, :-1, :] == 0.0))
    assert bool(jnp.all(h3.buffer[1, -1, :] == 3.0))
    assert int(h3.step_count[1]) == 1

    # Env 2 (done=0): same as env 0.
    assert bool(jnp.all(h3.buffer[2, -1, :] == 3.0))
    assert int(h3.step_count[2]) == 3

    # Env 3 (done=1): same as env 1.
    assert bool(jnp.all(h3.buffer[3, :-1, :] == 0.0))
    assert int(h3.step_count[3]) == 1


def test_step_count_saturates_at_history_len():
    K = 4
    h = init_history(num_envs=1, history_len=K, obs_dim=3)
    # Run more than K steps without terminations.
    for i in range(10):
        h = history_step(
            h, jnp.ones((1, 3)) * (i + 1.0),
            jnp.zeros((1,), dtype=jnp.int32),
        )
    assert int(h.step_count[0]) == K


def test_history_preserves_buffer_dtype():
    h = init_history(2, 4, 3)
    assert h.buffer.dtype == jnp.float32
    obs = jnp.ones((2, 3), dtype=jnp.float32)
    h2 = history_step(h, obs, jnp.zeros((2,), dtype=jnp.int32))
    assert h2.buffer.dtype == jnp.float32


def test_history_seed_equivalent_to_step_with_done():
    """``history_seed`` should equal ``history_step`` with done=1."""
    h1 = init_history(3, 5, 4)
    obs = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    h1 = history_seed(h1, obs)

    h2 = init_history(3, 5, 4)
    done = jnp.ones((3,), dtype=jnp.int32)
    h2 = history_step(h2, obs, done)

    assert bool(jnp.all(h1.buffer == h2.buffer))
    assert bool(jnp.all(h1.step_count == h2.step_count))
