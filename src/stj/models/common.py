from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
from flax import nnx


def dropout(x: jax.Array, rate: float, deterministic: bool, key: Optional[jax.Array]) -> jax.Array:
    if deterministic or rate <= 0.0:
        return x
    if key is None:
        raise ValueError("Dropout requires a PRNG key when deterministic=False")
    keep_prob = 1.0 - rate
    mask = jax.random.bernoulli(key, keep_prob, shape=x.shape)
    return jnp.where(mask, x / keep_prob, 0.0)


def drop_path(x: jax.Array, rate: float, deterministic: bool, key: Optional[jax.Array]) -> jax.Array:
    """Per-sample stochastic depth: drops entire residual branch."""
    if deterministic or rate <= 0.0:
        return x
    if key is None:
        raise ValueError("drop_path requires a PRNG key when deterministic=False")
    keep_prob = 1.0 - rate
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = jax.random.bernoulli(key, keep_prob, shape=shape)
    return jnp.where(mask, x / keep_prob, 0.0)


class LayerScale(nnx.Module):
    """Learnable per-channel scaling (ViT-5 LayerScale)."""

    def __init__(self, d_model: int, init_value: float = 1e-4):
        self.gamma = nnx.Param(jnp.full((d_model,), init_value, dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x * self.gamma


def rotate_half(x: jax.Array) -> jax.Array:
    dim = x.shape[-1]
    # For odd dim, rotate only the first dim-1 (even) elements and keep the last one.
    if dim % 2 == 1:
        x_even = x[..., :dim - 1]
        x1 = x_even[..., ::2]
        x2 = x_even[..., 1::2]
        out = jnp.stack((-x2, x1), axis=-1).reshape(*x.shape[:-1], dim - 1)
        return jnp.concatenate([out, x[..., -1:]], axis=-1)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out = jnp.stack((-x2, x1), axis=-1)
    return out.reshape(x.shape)


def build_rope_cache(seq_len: int, dim: int, dtype=jnp.float32) -> tuple[jax.Array, jax.Array]:
    half_dim = dim // 2
    inv_freq = 1.0 / (10000 ** (jnp.arange(0, half_dim, dtype=dtype) / float(half_dim)))
    positions = jnp.arange(seq_len, dtype=dtype)
    freqs = jnp.einsum("i,j->ij", positions, inv_freq)
    cos = jnp.repeat(jnp.cos(freqs), 2, axis=-1)
    sin = jnp.repeat(jnp.sin(freqs), 2, axis=-1)
    # When dim is odd, repeat produces 2*(dim//2) = dim-1 columns.
    # Pad with cos=1, sin=0 so the last dimension passes through unchanged.
    if dim % 2 == 1:
        cos = jnp.concatenate([cos, jnp.ones((seq_len, 1), dtype=dtype)], axis=-1)
        sin = jnp.concatenate([sin, jnp.zeros((seq_len, 1), dtype=dtype)], axis=-1)
    return cos, sin


def build_rope_2d_cache(
    grid_h: int, grid_w: int, dim: int, *,
    theta: float = 10000.0, dtype=jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Factorized 2D RoPE. First half of dim = row freqs, second half = col freqs."""
    half = dim // 2
    quarter = half // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, quarter, dtype=dtype) / float(quarter)))
    rows = jnp.arange(grid_h, dtype=dtype)
    cols = jnp.arange(grid_w, dtype=dtype)
    row_freqs = jnp.einsum("i,j->ij", rows, inv_freq)   # (H, quarter)
    col_freqs = jnp.einsum("i,j->ij", cols, inv_freq)   # (W, quarter)
    row_freqs = jnp.repeat(row_freqs, grid_w, axis=0)    # (H*W, quarter)
    col_freqs = jnp.tile(col_freqs, (grid_h, 1))         # (H*W, quarter)
    row_cos = jnp.repeat(jnp.cos(row_freqs), 2, axis=-1)  # (H*W, half)
    row_sin = jnp.repeat(jnp.sin(row_freqs), 2, axis=-1)
    col_cos = jnp.repeat(jnp.cos(col_freqs), 2, axis=-1)  # (H*W, half)
    col_sin = jnp.repeat(jnp.sin(col_freqs), 2, axis=-1)
    cos = jnp.concatenate([row_cos, col_cos], axis=-1)    # (H*W, dim)
    sin = jnp.concatenate([row_sin, col_sin], axis=-1)
    return cos, sin


def apply_rope(
    q: jax.Array,
    k: jax.Array,
    *,
    rope_cache: Optional[tuple[jax.Array, jax.Array]] = None,
) -> tuple[jax.Array, jax.Array]:
    if rope_cache is None:
        seq_len = q.shape[-2]
        head_dim = q.shape[-1]
        rope_cache = build_rope_cache(seq_len, head_dim, dtype=q.dtype)
    cos, sin = rope_cache
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def alibi_slopes(n_heads: int, dtype=jnp.float32) -> jax.Array:
    powers = 2 ** math.floor(math.log2(n_heads))
    base = 2 ** (-(2 ** -(math.log2(powers) - 3)))
    slopes = jnp.power(base, jnp.arange(1, powers + 1, dtype=dtype))
    if powers != n_heads:
        extra = 2 ** (-(2 ** -(math.log2(2 * powers) - 3)))
        extra_slopes = jnp.power(extra, jnp.arange(1, 1 + 2 * (n_heads - powers), 2, dtype=dtype))
        slopes = jnp.concatenate([slopes, extra_slopes], axis=0)
    return slopes[:n_heads]


def build_attention_bias_base(
    seq_len: int,
    *,
    n_heads: int,
    sliding_window: Optional[int],
    use_alibi: bool,
    dtype=jnp.float32,
) -> jax.Array:
    neg_inf = jnp.array(-1e30, dtype=dtype)
    q_positions = jnp.arange(seq_len)
    k_positions = jnp.arange(seq_len)
    causal = k_positions[None, :] <= q_positions[:, None]
    if sliding_window is not None:
        causal = causal & ((q_positions[:, None] - k_positions[None, :]) < sliding_window)
    bias = jnp.where(causal, 0.0, neg_inf).astype(dtype)
    bias = bias[None, None, :, :]

    if use_alibi:
        slopes = alibi_slopes(n_heads, dtype=dtype)[:, None, None]
        distance = (q_positions[:, None] - k_positions[None, :]).astype(dtype)
        distance = jnp.where(distance >= 0, -distance, 0.0)
        bias = bias + slopes[None, :, :, :] * distance[None, None, :, :]
    return bias


def build_bidirectional_attention_bias(seq_len: int, *, dtype=jnp.float32) -> jax.Array:
    """Non-causal attention bias for bidirectional models (e.g. video/vision encoders)."""
    return jnp.zeros((1, 1, seq_len, seq_len), dtype=dtype)


def attention_bias_from_inputs(
    *,
    base_bias: jax.Array,
    attention_mask: Optional[jax.Array],
    attention_bias: Optional[jax.Array],
    document_ids: Optional[jax.Array],
    dtype=jnp.float32,
) -> jax.Array:
    neg_inf = jnp.array(-1e30, dtype=dtype)
    bias = base_bias.astype(dtype)

    if attention_mask is not None:
        mask = attention_mask.astype(bool)
        key_mask = mask[:, None, None, :]
        query_mask = mask[:, None, :, None]
        mask_bias = jnp.where(query_mask & key_mask, 0.0, neg_inf)
        bias = bias + mask_bias.astype(dtype)

    if document_ids is not None:
        same_doc = document_ids[:, None, :, None] == document_ids[:, None, None, :]
        doc_bias = jnp.where(same_doc, 0.0, neg_inf)
        bias = bias + doc_bias.astype(dtype)

    if attention_bias is not None:
        if attention_bias.ndim == 3:
            attention_bias = attention_bias[:, None, :, :]
        bias = bias + attention_bias.astype(dtype)
    return bias


class Dense(nnx.Module):
    def __init__(self, in_features: int, out_features: int, *, use_bias: bool, rngs: nnx.Rngs):
        k1 = rngs.params()
        limit = 1.0 / math.sqrt(max(in_features, 1))
        self.kernel = nnx.Param(
            jax.random.uniform(k1, (in_features, out_features), minval=-limit, maxval=limit)
        )
        self.bias = nnx.Param(jnp.zeros((out_features,), dtype=jnp.float32)) if use_bias else None

    def __call__(self, x: jax.Array) -> jax.Array:
        y = jnp.einsum("...i,io->...o", x, self.kernel)
        if self.bias is not None:
            y = y + self.bias
        return y


class TokenEmbedding(nnx.Module):
    def __init__(self, vocab_size: int, features: int, *, rngs: nnx.Rngs):
        key = rngs.params()
        self.embedding = nnx.Param(jax.random.normal(key, (vocab_size, features)) * 0.02)

    def __call__(self, input_ids: jax.Array) -> jax.Array:
        return self.embedding[input_ids]

    def attend(self, x: jax.Array) -> jax.Array:
        return jnp.einsum("...d,vd->...v", x, self.embedding)


class LearnedPositionEmbedding(nnx.Module):
    def __init__(self, max_length: int, features: int, *, rngs: nnx.Rngs):
        key = rngs.params()
        self.embedding = nnx.Param(jax.random.normal(key, (max_length, features)) * 0.01)

    def __call__(self, positions: jax.Array) -> jax.Array:
        return self.embedding[positions]


class RMSNorm(nnx.Module):
    def __init__(self, features: int, *, eps: float):
        self.scale = nnx.Param(jnp.ones((features,), dtype=jnp.float32))
        self.eps = eps

    def __call__(self, x: jax.Array) -> jax.Array:
        orig_dtype = x.dtype
        x = x.astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + self.eps)
        return ((x / rms) * self.scale).astype(orig_dtype)


class FeedForward(nnx.Module):
    def __init__(self, d_model: int, hidden_size: int, *, activation: str, use_bias: bool, rngs: nnx.Rngs):
        self.activation = activation
        if activation == "swiglu":
            self.gate_proj = Dense(d_model, hidden_size, use_bias=use_bias, rngs=rngs)
            self.up_proj = Dense(d_model, hidden_size, use_bias=use_bias, rngs=rngs)
        else:
            self.up_proj = Dense(d_model, hidden_size, use_bias=use_bias, rngs=rngs)
            self.gate_proj = None
        self.down_proj = Dense(hidden_size, d_model, use_bias=use_bias, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.activation == "swiglu":
            gate = jax.nn.silu(self.gate_proj(x))
            hidden = gate * self.up_proj(x)
        else:
            hidden = self.up_proj(x)
            if self.activation == "relu":
                hidden = jax.nn.relu(hidden)
            else:
                hidden = jax.nn.gelu(hidden)
        return self.down_proj(hidden)
