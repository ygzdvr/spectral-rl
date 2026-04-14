from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig

from .common import Dense, RMSNorm, apply_rope, attention_bias_from_inputs


class MultiHeadAttention(nnx.Module):
    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs, branch_dim: int | None = None):
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.config = config
        self.head_dim = config.d_model // config.n_heads
        self.branch_dim = branch_dim if branch_dim is not None else config.d_model
        self.n_branch_heads = self.branch_dim // self.head_dim
        self.q_proj = Dense(config.d_model, self.branch_dim, use_bias=config.use_bias, rngs=rngs)
        self.k_proj = Dense(config.d_model, self.branch_dim, use_bias=config.use_bias, rngs=rngs)
        self.v_proj = Dense(config.d_model, self.branch_dim, use_bias=config.use_bias, rngs=rngs)
        self.out_proj = Dense(self.branch_dim, self.branch_dim, use_bias=config.use_bias, rngs=rngs)
        self.qk_norm = config.qk_norm
        if config.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if config.head_gating:
            key = rngs.params()
            limit = 1.0 / math.sqrt(max(self.head_dim, 1))
            self.W_gate = nnx.Param(
                jax.random.uniform(key, (self.n_branch_heads, self.head_dim, self.head_dim), minval=-limit, maxval=limit)
            )

    def __call__(
        self,
        x: jax.Array,
        *,
        rope_cache: Optional[tuple[jax.Array, jax.Array]] = None,
        attention_bias_base: Optional[jax.Array] = None,
        attention_mask: Optional[jax.Array] = None,
        attention_bias: Optional[jax.Array] = None,
        document_ids: Optional[jax.Array] = None,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        bsz, seq_len, _ = x.shape
        # q/k/v in (B, T, N, H) layout for jax.nn.dot_product_attention
        q = self.q_proj(x).reshape(bsz, seq_len, self.n_branch_heads, self.head_dim)
        k = self.k_proj(x).reshape(bsz, seq_len, self.n_branch_heads, self.head_dim)
        v = self.v_proj(x).reshape(bsz, seq_len, self.n_branch_heads, self.head_dim)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.config.rope:
            # apply_rope expects (B, N, T, H), transpose in and out
            q_t = q.transpose(0, 2, 1, 3)
            k_t = k.transpose(0, 2, 1, 3)
            q_t, k_t = apply_rope(q_t, k_t, rope_cache=rope_cache)
            q = q_t.transpose(0, 2, 1, 3)
            k = k_t.transpose(0, 2, 1, 3)
        if attention_bias_base is None:
            raise ValueError("attention_bias_base must be provided")
        bias = attention_bias_from_inputs(
            base_bias=attention_bias_base,
            attention_mask=attention_mask,
            attention_bias=attention_bias,
            document_ids=document_ids,
            dtype=q.dtype,
        )
        output = jax.nn.dot_product_attention(q, k, v, bias=bias)
        # Head dropout: drop entire attention heads stochastically
        if self.config.head_dropout > 0.0 and not deterministic:
            if dropout_key is None:
                raise ValueError("head_dropout requires a PRNG key when deterministic=False")
            keep_prob = 1.0 - self.config.head_dropout
            head_mask = jax.random.bernoulli(dropout_key, keep_prob, shape=(bsz, 1, self.n_branch_heads, 1))
            output = jnp.where(head_mask, output / keep_prob, 0.0)
        # Head gating: per-head learned gating with SiLU
        if self.config.head_gating:
            x_heads = x.reshape(bsz, seq_len, self.n_branch_heads, self.head_dim)
            gate = jax.nn.silu(jnp.einsum("bshe,hef->bshf", x_heads, self.W_gate))
            output = output * gate
        output = output.reshape(bsz, seq_len, self.branch_dim)
        return self.out_proj(output)
