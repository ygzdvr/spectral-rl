"""Mixer-backed Actor and Critic networks using ``BlockFactory``.

Architecture (per-network):
    obs_history: (B, K, obs_dim)
        -> Dense(obs_dim -> d_model) [fp32]
        -> + LearnedPositionEmbedding(K)
        -> cast to compute_dtype (bf16)
        -> bidirectional attention bias (zeros)
        -> stack of BlockFactory blocks
        -> RMSNorm
        -> cast to fp32
        -> last-token readout (x[:, -1, :])
        -> linear head (small-init for mean; full-scale for value)

Actor and critic are separate networks with independent torsos (standard PPO
practice for continuous control). They are combined into a single ``ActorCritic``
module so one ``nnx.Optimizer`` covers both.

See PLAN.md §5.3.
"""
from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig, dtype_from_name
from stj.models.blocks import BlockFactory
from stj.models.common import (
    Dense,
    LearnedPositionEmbedding,
    RMSNorm,
    build_bidirectional_attention_bias,
)


# ---------------------------------------------------------------------------
# Shared torso
# ---------------------------------------------------------------------------


class MixerTorso(nnx.Module):
    """Observation-history encoder: Dense + PosEmbed + Blocks + RMSNorm.

    Produces a ``(B, d_model)`` summary via last-token readout.
    """

    def __init__(
        self,
        obs_dim: int,
        model_cfg: ModelConfig,
        *,
        history_len: int,
        rngs: nnx.Rngs,
    ):
        self.model_cfg = model_cfg
        self.history_len = history_len
        self.input_proj = Dense(obs_dim, model_cfg.d_model, use_bias=False, rngs=rngs)
        self.pos_embed = LearnedPositionEmbedding(
            history_len, model_cfg.d_model, rngs=rngs
        )
        self.blocks = nnx.List(
            [
                BlockFactory.build(model_cfg, rngs=rngs, block_type=bt)
                for bt in model_cfg.resolved_block_types()
            ]
        )
        self.ln_f = RMSNorm(model_cfg.d_model, eps=model_cfg.rms_norm_eps)

    def __call__(
        self,
        obs_history: jax.Array,
        *,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Encode ``(B, K, obs_dim)`` -> ``(B, d_model)`` last-token readout."""
        _, K, _ = obs_history.shape
        # Start in fp32; input may already be fp32 post-normalization.
        x = self.input_proj(obs_history.astype(jnp.float32))
        positions = jnp.arange(K, dtype=jnp.int32)
        x = x + self.pos_embed(positions)[None, :, :]

        compute_dtype = dtype_from_name(self.model_cfg.compute_dtype)
        x = x.astype(compute_dtype)

        bias = build_bidirectional_attention_bias(K, dtype=x.dtype)

        block_keys: list[Optional[jax.Array]]
        if dropout_key is not None:
            block_keys = list(jax.random.split(dropout_key, len(self.blocks)))
        else:
            block_keys = [None] * len(self.blocks)

        for block, bk in zip(self.blocks, block_keys):
            x = block(
                x,
                attention_bias_base=bias,
                deterministic=deterministic,
                dropout_key=bk,
            )

        x = self.ln_f(x)
        x = x.astype(jnp.float32)
        # Last-token readout: position K-1 is the newest observation.
        return x[:, -1, :]


# ---------------------------------------------------------------------------
# Actor
# ---------------------------------------------------------------------------


class MixerActor(nnx.Module):
    """Diagonal-Gaussian policy with optional tanh squashing applied outside.

    Returns (mean, log_std). Action sampling lives in ``stj.rl.losses`` so the
    same code path serves rollout + training.
    """

    _MEAN_INIT_SCALE: float = 0.01         # small-init for near-uniform initial policy
    _LOG_STD_CLIP_MIN: float = -5.0
    _LOG_STD_CLIP_MAX: float = 2.0

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        model_cfg: ModelConfig,
        *,
        history_len: int,
        state_dependent_log_std: bool = True,
        rngs: nnx.Rngs,
    ):
        self.action_dim = action_dim
        self.state_dependent_log_std = state_dependent_log_std
        self.torso = MixerTorso(
            obs_dim, model_cfg, history_len=history_len, rngs=rngs
        )

        limit = 1.0 / math.sqrt(model_cfg.d_model)

        # Mean head: small-init so tanh(mean) ~ 0 at start.
        mean_key = rngs.params()
        self.mean_kernel = nnx.Param(
            jax.random.uniform(
                mean_key,
                (model_cfg.d_model, action_dim),
                minval=-limit,
                maxval=limit,
            )
            * self._MEAN_INIT_SCALE
        )
        self.mean_bias = nnx.Param(jnp.zeros((action_dim,), dtype=jnp.float32))

        if state_dependent_log_std:
            ls_key = rngs.params()
            self.log_std_kernel = nnx.Param(
                jax.random.uniform(
                    ls_key,
                    (model_cfg.d_model, action_dim),
                    minval=-limit,
                    maxval=limit,
                )
                * self._MEAN_INIT_SCALE
            )
            self.log_std_bias = nnx.Param(
                jnp.zeros((action_dim,), dtype=jnp.float32)
            )
        else:
            # State-independent log_std: one param vector, not a head.
            self.log_std = nnx.Param(
                jnp.zeros((action_dim,), dtype=jnp.float32)
            )

    def __call__(
        self,
        obs_history: jax.Array,
        *,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> tuple[jax.Array, jax.Array]:
        h = self.torso(
            obs_history, deterministic=deterministic, dropout_key=dropout_key
        )  # (B, d_model), fp32
        # Explicit ``[...]`` unboxing to match the ``vision.py`` head pattern:
        # ``h @ nnx.Param`` is ambiguous; ``h @ nnx.Param[...]`` gives a plain array.
        mean = h @ self.mean_kernel[...] + self.mean_bias[...]     # (B, action_dim)
        if self.state_dependent_log_std:
            log_std_raw = h @ self.log_std_kernel[...] + self.log_std_bias[...]
        else:
            log_std_raw = jnp.broadcast_to(self.log_std[...][None, :], mean.shape)
        log_std = jnp.clip(log_std_raw, self._LOG_STD_CLIP_MIN, self._LOG_STD_CLIP_MAX)
        return mean, log_std


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------


class MixerCritic(nnx.Module):
    """Scalar value head V(obs_history). Separate torso from the actor."""

    def __init__(
        self,
        obs_dim: int,
        model_cfg: ModelConfig,
        *,
        history_len: int,
        rngs: nnx.Rngs,
    ):
        self.torso = MixerTorso(
            obs_dim, model_cfg, history_len=history_len, rngs=rngs
        )

        limit = 1.0 / math.sqrt(model_cfg.d_model)
        vk = rngs.params()
        # Full-scale init for value head (standard PPO).
        self.value_kernel = nnx.Param(
            jax.random.uniform(
                vk, (model_cfg.d_model, 1), minval=-limit, maxval=limit
            )
        )
        self.value_bias = nnx.Param(jnp.zeros((1,), dtype=jnp.float32))

    def __call__(
        self,
        obs_history: jax.Array,
        *,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        h = self.torso(
            obs_history, deterministic=deterministic, dropout_key=dropout_key
        )  # (B, d_model)
        value = h @ self.value_kernel[...] + self.value_bias[...]  # (B, 1)
        return value[..., 0]


# ---------------------------------------------------------------------------
# Combined ActorCritic (for a single nnx.Optimizer)
# ---------------------------------------------------------------------------


class ActorCritic(nnx.Module):
    """Combines ``MixerActor`` + ``MixerCritic`` into one nnx module.

    This is the unit that ``nnx.Optimizer`` wraps. Actor and critic have
    independent parameters (no weight sharing), but gradients from both flow
    through a single optimizer update.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        model_cfg: ModelConfig,
        *,
        history_len: int,
        state_dependent_log_std: bool = True,
        rngs: nnx.Rngs,
    ):
        self.actor = MixerActor(
            obs_dim,
            action_dim,
            model_cfg,
            history_len=history_len,
            state_dependent_log_std=state_dependent_log_std,
            rngs=rngs,
        )
        self.critic = MixerCritic(
            obs_dim, model_cfg, history_len=history_len, rngs=rngs
        )

    def forward_all(
        self,
        obs_history: jax.Array,
        *,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run both actor and critic on the same obs_history.

        During training we call this inside the loss function so a single
        forward pass over the batch produces (mean, log_std, value).
        """
        if dropout_key is not None:
            ka, kc = jax.random.split(dropout_key)
        else:
            ka = kc = None
        mean, log_std = self.actor(
            obs_history, deterministic=deterministic, dropout_key=ka
        )
        value = self.critic(
            obs_history, deterministic=deterministic, dropout_key=kc
        )
        return mean, log_std, value
