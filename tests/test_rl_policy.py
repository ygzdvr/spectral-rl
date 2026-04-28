"""Forward-pass tests for ``MixerActor`` / ``MixerCritic`` / ``ActorCritic``.

Covers all 7 block types used in the niche-map sweep, plus state-indep log_std,
log_std clipping, and ``nnx.split`` / ``nnx.merge`` round-trip.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from stj.config import ModelConfig
from stj.rl import ActorCritic, MixerActor, MixerCritic


def _make_model_cfg(block_type: str, d_model: int = 32, K: int = 8) -> ModelConfig:
    kwargs = dict(
        d_model=d_model,
        n_layers=2,
        n_heads=4,
        max_sequence_length=K,
        mlp_ratio=2.0,
        block_type=block_type,
        rope=False,
        alibi=False,
        stu_num_eigh=4,
        mamba_expand=2,
        mamba_d_conv=4,
        mamba_headdim=8,
        mamba_chunk_size=K,
        compute_dtype="bf16",
    )
    if block_type == "attn_stu_mamba":
        kwargs.update(attn_ratio=2.0, stu_ratio=1.0, mamba_ratio=1.0)
    elif block_type in ("attn_stu", "attn_mamba", "stu_mamba"):
        kwargs.update(attn_ratio=2.0, stu_ratio=2.0, mamba_ratio=2.0)
    return ModelConfig(**kwargs)


@pytest.mark.parametrize(
    "block_type",
    [
        "attn",
        "stu",
        "mamba",
        "attn_stu",
        "attn_mamba",
        "stu_mamba",
        "attn_stu_mamba",
    ],
)
def test_actor_critic_forward_all_blocks(block_type):
    OBS, ACT, K, B = 11, 5, 8, 3
    cfg = _make_model_cfg(block_type, K=K)
    ac = ActorCritic(
        obs_dim=OBS,
        action_dim=ACT,
        model_cfg=cfg,
        history_len=K,
        rngs=nnx.Rngs(0),
    )
    x = jnp.ones((B, K, OBS))
    mean, log_std, value = ac.forward_all(x, deterministic=True)
    assert mean.shape == (B, ACT)
    assert log_std.shape == (B, ACT)
    assert value.shape == (B,)
    assert bool(jnp.all(jnp.isfinite(mean)))
    assert bool(jnp.all(jnp.isfinite(log_std)))
    assert bool(jnp.all(jnp.isfinite(value)))


def test_standalone_actor_returns_correct_shapes():
    OBS, ACT, K, B = 7, 3, 4, 2
    cfg = _make_model_cfg("attn", K=K)
    actor = MixerActor(OBS, ACT, cfg, history_len=K, rngs=nnx.Rngs(0))
    mean, log_std = actor(jnp.ones((B, K, OBS)))
    assert mean.shape == (B, ACT)
    assert log_std.shape == (B, ACT)


def test_standalone_critic_returns_scalar_per_batch():
    OBS, K, B = 7, 4, 2
    cfg = _make_model_cfg("stu", K=K)
    critic = MixerCritic(OBS, cfg, history_len=K, rngs=nnx.Rngs(0))
    v = critic(jnp.ones((B, K, OBS)))
    assert v.shape == (B,)


def test_state_independent_log_std_broadcasts():
    OBS, ACT, K, B = 8, 4, 8, 3
    cfg = _make_model_cfg("attn", K=K)
    ac = ActorCritic(
        obs_dim=OBS,
        action_dim=ACT,
        model_cfg=cfg,
        history_len=K,
        state_dependent_log_std=False,
        rngs=nnx.Rngs(0),
    )
    x = jax.random.normal(jax.random.PRNGKey(0), (B, K, OBS))
    _, log_std, _ = ac.forward_all(x, deterministic=True)
    # Every row shares the same parameter vector.
    for i in range(1, B):
        assert bool(jnp.all(log_std[0] == log_std[i]))


def test_log_std_clipping_bounds():
    OBS, ACT, K = 8, 4, 8
    cfg = _make_model_cfg("attn", K=K)
    ac = ActorCritic(OBS, ACT, cfg, history_len=K, rngs=nnx.Rngs(0))
    # Extreme input pushes log_std heads to saturate, but output must stay in [-5, 2].
    x = jnp.ones((3, K, OBS)) * 100.0
    _, log_std, _ = ac.forward_all(x)
    assert float(jnp.min(log_std)) >= MixerActor._LOG_STD_CLIP_MIN - 1e-6
    assert float(jnp.max(log_std)) <= MixerActor._LOG_STD_CLIP_MAX + 1e-6


def test_nnx_split_merge_round_trip_produces_identical_forward():
    OBS, ACT, K, B = 8, 4, 8, 3
    cfg = _make_model_cfg("attn_stu_mamba", K=K)
    ac = ActorCritic(OBS, ACT, cfg, history_len=K, rngs=nnx.Rngs(0))
    graphdef, params = nnx.split(ac)
    ac2 = nnx.merge(graphdef, params)

    x = jax.random.normal(jax.random.PRNGKey(1), (B, K, OBS))
    m1, s1, v1 = ac.forward_all(x, deterministic=True)
    m2, s2, v2 = ac2.forward_all(x, deterministic=True)
    assert bool(jnp.allclose(m1, m2))
    assert bool(jnp.allclose(s1, s2))
    assert bool(jnp.allclose(v1, v2))


def test_actor_and_critic_have_independent_parameters():
    """Changing actor params must not affect the critic forward, and vice-versa."""
    OBS, ACT, K, B = 8, 4, 8, 3
    cfg = _make_model_cfg("attn", K=K)
    ac = ActorCritic(OBS, ACT, cfg, history_len=K, rngs=nnx.Rngs(0))
    x = jnp.ones((B, K, OBS))
    _, _, v_before = ac.forward_all(x)

    # Mutate only an actor parameter.
    ac.actor.mean_bias = nnx.Param(
        ac.actor.mean_bias[...] + 1.0
    )
    _, _, v_after = ac.forward_all(x)
    assert bool(jnp.allclose(v_before, v_after)), "critic output should not depend on actor params"
