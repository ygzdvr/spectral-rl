from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig

from .common import Dense, FeedForward


class MLPMixer(nnx.Module):
    """Per-token MLP with no cross-token interaction (no sequence mixing baseline)."""

    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs):
        hidden = int(config.d_model * config.mlp_ratio)
        self.ff = FeedForward(
            config.d_model,
            hidden,
            activation=config.activation,
            use_bias=config.use_bias,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.ff(x)


class RNNMixer(nnx.Module):
    """Elman RNN using jax.lax.scan."""

    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs):
        d = config.d_model
        self.W_ih = Dense(d, d, use_bias=True, rngs=rngs)
        self.W_hh = Dense(d, d, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        # x: (batch, length, d_model)
        def step(h, x_t):
            h = jax.nn.tanh(self.W_ih(x_t) + self.W_hh(h))
            return h, h

        batch = x.shape[0]
        h0 = jnp.zeros((batch, x.shape[-1]))
        _, ys = jax.lax.scan(step, h0, x.swapaxes(0, 1))
        return ys.swapaxes(0, 1)  # (batch, length, d_model)


class LSTMMixer(nnx.Module):
    """Standard LSTM with forget/input/output gates using jax.lax.scan."""

    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs):
        d = config.d_model
        # Combined projection for all 4 gates: forget, input, output, cell candidate
        self.W_i = Dense(d, 4 * d, use_bias=True, rngs=rngs)
        self.W_h = Dense(d, 4 * d, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        d = x.shape[-1]

        def step(carry, x_t):
            h, c = carry
            gates = self.W_i(x_t) + self.W_h(h)
            f, i, o, g = jnp.split(gates, 4, axis=-1)
            f = jax.nn.sigmoid(f)
            i = jax.nn.sigmoid(i)
            o = jax.nn.sigmoid(o)
            g = jnp.tanh(g)
            c = f * c + i * g
            h = o * jnp.tanh(c)
            return (h, c), h

        batch = x.shape[0]
        h0 = jnp.zeros((batch, d))
        c0 = jnp.zeros((batch, d))
        _, ys = jax.lax.scan(step, (h0, c0), x.swapaxes(0, 1))
        return ys.swapaxes(0, 1)
