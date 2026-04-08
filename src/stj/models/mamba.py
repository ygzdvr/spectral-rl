"""Mamba-1 and Mamba-2 selective state space models in JAX.

Mamba-1 reference: Gu & Dao, "Mamba: Linear-Time Sequence Modeling with
Selective State Spaces" (2023).  Follows ``mamba_ssm.modules.mamba_simple.Mamba``.

Mamba-2 reference: Dao & Gu, "Transformers are SSMs: Generalized Models and
Efficient Algorithms Through Structured State Space Duality" (2024).
Follows the reference/simple discrete SSD path in
``mamba_ssm.modules.mamba2_simple.Mamba2Simple`` and ``ssd_minimal.py``
rather than the full optimized ``mamba_ssm.modules.mamba2.Mamba2`` module.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig

from .common import Dense


# ---------------------------------------------------------------------------
# Causal depthwise 1-D convolution
# ---------------------------------------------------------------------------


def _causal_depthwise_conv1d(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None = None,
) -> jax.Array:
    """Causal depthwise 1-D convolution.

    Args:
        x: (batch, length, channels)
        weight: (channels, kernel_size)
        bias: (channels,) or ``None``
    Returns: (batch, length, channels)
    """
    K = weight.shape[1]
    # Left-pad for causality so output[t] depends only on x[t-K+1..t].
    x_padded = jnp.pad(x, ((0, 0), (K - 1, 0), (0, 0)))
    # Transpose to channels-first for ``lax.conv_general_dilated``.
    x_t = jnp.transpose(x_padded, (0, 2, 1))  # (B, C, L+K-1)
    w = weight[:, None, :]  # (C, 1, K)
    out = jax.lax.conv_general_dilated(
        x_t,
        w,
        window_strides=(1,),
        padding="VALID",
        feature_group_count=x.shape[-1],
        dimension_numbers=("NCH", "OIH", "NCH"),
    )  # (B, C, L)
    if bias is not None:
        out = out + bias[:, None]
    return jnp.transpose(out, (0, 2, 1))  # (B, L, C)


# ---------------------------------------------------------------------------
# Mamba-1: selective scan (ZOH discretization)
# ---------------------------------------------------------------------------


def _selective_scan(
    x: jax.Array,
    dt: jax.Array,
    A: jax.Array,
    B: jax.Array,
    C: jax.Array,
    D: jax.Array,
) -> jax.Array:
    """Selective scan with ZOH discretization.

    Recurrence per time-step *t*::

        h[t] = exp(dt[t] * A) * h[t-1]  +  dt[t] * B[t] * x[t]
        y[t] = C[t] @ h[t]  +  D * x[t]

    All inputs must be float32 for numerical stability.

    Args:
        x:  (batch, length, d_inner)
        dt: (batch, length, d_inner) -- after softplus
        A:  (d_inner, d_state)       -- negative
        B:  (batch, length, d_state) -- input-dependent
        C:  (batch, length, d_state) -- input-dependent
        D:  (d_inner,)
    Returns: (batch, length, d_inner)
    """
    batch, _, d_inner = x.shape
    d_state = A.shape[1]

    def step_fn(state, inputs):
        x_t, dt_t, B_t, C_t = inputs
        # state: (batch, d_inner, d_state)
        dA = jnp.exp(dt_t[:, :, None] * A[None, :, :])
        dB_x = dt_t[:, :, None] * B_t[:, None, :] * x_t[:, :, None]
        state = dA * state + dB_x
        y_t = jnp.einsum("bdn,bn->bd", state, C_t)
        return state, y_t

    init = jnp.zeros((batch, d_inner, d_state))
    _, ys = jax.lax.scan(
        step_fn,
        init,
        (
            x.swapaxes(0, 1),
            dt.swapaxes(0, 1),
            B.swapaxes(0, 1),
            C.swapaxes(0, 1),
        ),
    )
    y = ys.swapaxes(0, 1)  # (batch, length, d_inner)
    return y + x * D[None, None, :]


# ---------------------------------------------------------------------------
# Mamba-2: SSD (State Space Duality) core algorithm
# ---------------------------------------------------------------------------


def _segsum(x: jax.Array) -> jax.Array:
    """Stable segment sum (Listing 1 from the Mamba-2 paper).

    Args:  x: (..., T)
    Returns: (..., T, T) lower-triangular segment-sum matrix.
    """
    T = x.shape[-1]
    # Broadcast x[..., d] across a new last axis of size T.
    x = jnp.broadcast_to(x[..., :, None], x.shape + (T,))
    # Keep only the strict lower triangle, zero above.
    mask = jnp.tril(jnp.ones((T, T), dtype=bool), k=-1)
    x = jnp.where(mask, x, 0.0)
    x_segsum = jnp.cumsum(x, axis=-2)
    # Mask upper triangle to -inf so that exp(segsum) = 0 there.
    causal = jnp.tril(jnp.ones((T, T), dtype=bool), k=0)
    return jnp.where(causal, x_segsum, jnp.array(-jnp.inf, dtype=x.dtype))


def _ssd(
    X: jax.Array,
    A: jax.Array,
    B: jax.Array,
    C: jax.Array,
    chunk_size: int,
) -> jax.Array:
    """SSD algorithm (Listing 1 from the Mamba-2 paper).

    All inputs should be float32.

    Args:
        X: (batch, length, n_heads, d_head) -- x * dt (pre-discretized)
        A: (batch, length, n_heads) -- A * dt (pre-discretized, negative)
        B: (batch, length, n_groups, d_state)
        C: (batch, length, n_groups, d_state)
        chunk_size: chunk length for block-diagonal decomposition
    Returns: (batch, length, n_heads, d_head)
    """
    batch, length, nheads, d_head = X.shape
    ngroups = B.shape[2]
    assert nheads % ngroups == 0, f"nheads={nheads} must be divisible by ngroups={ngroups}"
    heads_per_group = nheads // ngroups
    n_chunks = length // chunk_size
    L = chunk_size

    # Reshape into chunks: (batch, n_chunks, chunk_size, ...)
    X = X.reshape(batch, n_chunks, L, nheads, d_head)
    A = A.reshape(batch, n_chunks, L, nheads)
    B = B.reshape(batch, n_chunks, L, ngroups, B.shape[-1])
    C = C.reshape(batch, n_chunks, L, ngroups, C.shape[-1])

    # A cumulative sum: (batch, nheads, n_chunks, chunk_size)
    A = jnp.transpose(A, (0, 3, 1, 2))
    A_cs = jnp.cumsum(A, axis=-1)
    L_mat = jnp.exp(_segsum(A)).reshape(batch, ngroups, heads_per_group, n_chunks, L, L)
    X_grouped = X.reshape(batch, n_chunks, L, ngroups, heads_per_group, d_head)

    # -- 1. Intra-chunk (diagonal blocks) -----------------------------------
    Y_diag = jnp.einsum("bclgn,bcsgn,bgrcls,bcsgrp->bclgrp", C, B, L_mat, X_grouped)

    # -- 2. Chunk states -----------------------------------------------------
    decay = jnp.exp(A_cs[:, :, :, -1:] - A_cs).reshape(batch, ngroups, heads_per_group, n_chunks, L)
    states = jnp.einsum("bclgn,bgrcl,bclgrp->bcgrpn", B, decay, X_grouped)
    states = states.reshape(batch, n_chunks, nheads, d_head, B.shape[-1])

    # -- 3. Inter-chunk state passing ----------------------------------------
    init = jnp.zeros_like(states[:, :1])
    states = jnp.concatenate([init, states], axis=1)
    A_last = jnp.pad(A_cs[:, :, :, -1], ((0, 0), (0, 0), (1, 0)))
    decay_chunk = jnp.exp(_segsum(A_last))
    new_states = jnp.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]

    # -- 4. Off-diagonal (state -> output) -----------------------------------
    state_decay = jnp.exp(A_cs).reshape(batch, ngroups, heads_per_group, n_chunks, L)
    states = states.reshape(batch, n_chunks, ngroups, heads_per_group, d_head, B.shape[-1])
    Y_off = jnp.einsum("bclgn,bcgrpn,bgrcl->bclgrp", C, states, state_decay)

    return (Y_diag + Y_off).reshape(batch, length, nheads, d_head)


# ---------------------------------------------------------------------------
# Mamba-1 Mixer
# ---------------------------------------------------------------------------


class MambaMixer(nnx.Module):
    """Mamba-1 selective state space model.

    Architecture follows ``mamba_ssm.modules.mamba_simple.Mamba``:

    * Input projection (split into SSM branch *x* and gate *z*)
    * Causal depthwise conv1d + SiLU on *x*
    * Input-dependent B, C, dt via ``x_proj`` (selective mechanism)
    * Low-rank ``dt_proj`` with inverse-softplus bias initialisation
    * ZOH-discretized selective scan via ``jax.lax.scan``
    * Multiplicative gating: ``y * silu(z)``
    * Output projection
    """

    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs, branch_dim: int | None = None):
        self.config = config
        d = config.d_model
        self.branch_dim = branch_dim if branch_dim is not None else d
        self.d_inner = self.branch_dim * config.mamba_expand
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.dt_rank = math.ceil(self.branch_dim / 16)

        # -- projections -----------------------------------------------------
        self.in_proj = Dense(d, 2 * self.d_inner, use_bias=config.use_bias, rngs=rngs)
        self.out_proj = Dense(self.d_inner, self.branch_dim, use_bias=config.use_bias, rngs=rngs)

        # x -> (dt, B, C)  (no bias, matching the reference)
        self.x_proj = Dense(
            self.d_inner,
            self.dt_rank + 2 * self.d_state,
            use_bias=False,
            rngs=rngs,
        )

        # -- depthwise causal conv1d -----------------------------------------
        k = rngs.params()
        limit = 1.0 / math.sqrt(self.d_conv)
        self.conv_weight = nnx.Param(
            jax.random.uniform(k, (self.d_inner, self.d_conv), minval=-limit, maxval=limit)
        )
        self.conv_bias = nnx.Param(jnp.zeros((self.d_inner,)))

        # -- low-rank dt projection ------------------------------------------
        k1, k2 = jax.random.split(rngs.params())
        dt_init_std = self.dt_rank**-0.5
        self.dt_proj_weight = nnx.Param(
            jax.random.uniform(
                k1, (self.dt_rank, self.d_inner), minval=-dt_init_std, maxval=dt_init_std
            )
        )
        # Bias initialised so that softplus(bias) in [dt_min, dt_max].
        dt = jnp.exp(
            jax.random.uniform(k2, (self.d_inner,)) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        )
        dt = jnp.clip(dt, min=1e-4)
        self.dt_bias = nnx.Param(dt + jnp.log(-jnp.expm1(-dt)))  # inv softplus

        # -- SSM parameters --------------------------------------------------
        # S4D real initialisation: A[d, n] = n+1
        A = jnp.broadcast_to(
            jnp.arange(1, self.d_state + 1, dtype=jnp.float32)[None, :],
            (self.d_inner, self.d_state),
        )
        self.A_log = nnx.Param(jnp.log(A))
        self.D = nnx.Param(jnp.ones((self.d_inner,)))

    def __call__(self, x: jax.Array) -> jax.Array:
        """Forward pass.  ``x``: (batch, length, d_model)."""
        dtype = x.dtype

        # 1. Expand + split into SSM branch and gate
        xz = self.in_proj(x)
        x_branch, z = jnp.split(xz, 2, axis=-1)

        # 2. Causal conv1d + SiLU
        x_branch = jax.nn.silu(
            _causal_depthwise_conv1d(x_branch, self.conv_weight, self.conv_bias)
        )

        # 3. Extract input-dependent SSM params (selective mechanism)
        x_dbl = self.x_proj(x_branch)  # (B, L, dt_rank + 2*d_state)
        dt_x, B_x, C_x = jnp.split(
            x_dbl, [self.dt_rank, self.dt_rank + self.d_state], axis=-1
        )

        # 4. Low-rank dt projection + bias + softplus
        dt = jnp.einsum("bld,do->blo", dt_x, self.dt_proj_weight)
        dt = jax.nn.softplus(dt + self.dt_bias[None, None, :])

        # 5. Selective scan in float32
        A = -jnp.exp(self.A_log.astype(jnp.float32))
        y = _selective_scan(
            x_branch.astype(jnp.float32),
            dt.astype(jnp.float32),
            A,
            B_x.astype(jnp.float32),
            C_x.astype(jnp.float32),
            self.D.astype(jnp.float32),
        )

        # 6. Gate with silu(z)
        y = y * jax.nn.silu(z.astype(jnp.float32))

        return self.out_proj(y.astype(dtype))


# ---------------------------------------------------------------------------
# Gated RMSNorm (Mamba-2)
# ---------------------------------------------------------------------------


class _GatedRMSNorm(nnx.Module):
    """RMSNorm with SiLU gating (``norm_before_gate=False``, the Mamba-2 default).

    ``output = RMSNorm(y * SiLU(z)) * scale``
    """

    def __init__(self, features: int, *, eps: float = 1e-5):
        self.scale = nnx.Param(jnp.ones((features,)))
        self.eps = eps

    def __call__(self, y: jax.Array, z: jax.Array) -> jax.Array:
        orig_dtype = y.dtype
        x = (y * jax.nn.silu(z)).astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + self.eps)
        return ((x / rms) * self.scale).astype(orig_dtype)


# ---------------------------------------------------------------------------
# Mamba-2 Mixer
# ---------------------------------------------------------------------------


class Mamba2Mixer(nnx.Module):
    """Mamba-2 with State Space Duality (SSD).

    Architecture follows the reference/simple discrete SSD path used by
    ``mamba_ssm.modules.mamba2_simple.Mamba2Simple`` and ``ssd_minimal.py``:

    * Single input projection producing gate *z*, conv input *xBC*, and per-head *dt*
    * Causal depthwise conv1d + SiLU on concatenated (x, B, C)
    * Multi-head SSD with chunk-wise parallel computation
    * Gated RMSNorm: ``RMSNorm(y * SiLU(z))``
    * Output projection
    """

    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs, branch_dim: int | None = None):
        self.config = config
        d = config.d_model
        self.branch_dim = branch_dim if branch_dim is not None else d
        self.d_inner = self.branch_dim * config.mamba_expand
        self.d_state = config.mamba_d_state
        self.d_conv = config.mamba_d_conv
        self.headdim = config.mamba_headdim
        self.ngroups = config.mamba_ngroups
        self.chunk_size = config.mamba_chunk_size

        assert self.d_inner % self.headdim == 0, (
            f"d_inner={self.d_inner} must be divisible by headdim={self.headdim}"
        )
        self.nheads = self.d_inner // self.headdim
        assert self.nheads % self.ngroups == 0, (
            f"nheads={self.nheads} must be divisible by ngroups={self.ngroups}"
        )

        # -- projections -----------------------------------------------------
        # Order: [z | xBC | dt]
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        d_in_proj = self.d_inner + conv_dim + self.nheads
        self.in_proj = Dense(d, d_in_proj, use_bias=config.use_bias, rngs=rngs)
        self.out_proj = Dense(self.d_inner, self.branch_dim, use_bias=config.use_bias, rngs=rngs)

        # -- depthwise causal conv1d on xBC ----------------------------------
        k = rngs.params()
        limit = 1.0 / math.sqrt(self.d_conv)
        self.conv_weight = nnx.Param(
            jax.random.uniform(k, (conv_dim, self.d_conv), minval=-limit, maxval=limit)
        )
        self.conv_bias = nnx.Param(jnp.zeros((conv_dim,)))

        # -- per-head dt bias (inverse-softplus initialised) -----------------
        k_dt = rngs.params()
        dt = jnp.exp(
            jax.random.uniform(k_dt, (self.nheads,)) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        )
        dt = jnp.clip(dt, min=1e-4)
        self.dt_bias = nnx.Param(dt + jnp.log(-jnp.expm1(-dt)))

        # -- per-head A (log-space) ------------------------------------------
        k_a = rngs.params()
        A = jnp.exp(
            jax.random.uniform(k_a, (self.nheads,)) * (math.log(16) - math.log(1))
            + math.log(1)
        )
        self.A_log = nnx.Param(jnp.log(A))

        # -- per-head skip D -------------------------------------------------
        self.D = nnx.Param(jnp.ones((self.nheads,)))

        # -- gated RMSNorm ---------------------------------------------------
        self.norm = _GatedRMSNorm(self.d_inner)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Forward pass.  ``x``: (batch, length, d_model)."""
        dtype = x.dtype
        batch, seq_len, _ = x.shape

        # 1. Project: [z | xBC | dt]
        zxbcdt = self.in_proj(x)
        split1 = self.d_inner
        split2 = self.d_inner + self.d_inner + 2 * self.ngroups * self.d_state
        z = zxbcdt[..., :split1]                          # (B, L, d_inner)
        xBC = zxbcdt[..., split1:split2]                  # (B, L, conv_dim)
        dt = zxbcdt[..., split2:]                         # (B, L, nheads)

        # 2. Causal conv1d + SiLU on xBC
        xBC = jax.nn.silu(
            _causal_depthwise_conv1d(xBC, self.conv_weight, self.conv_bias)
        )

        # 3. Split xBC -> x_ssm, B, C
        s1 = self.d_inner
        s2 = self.d_inner + self.ngroups * self.d_state
        x_ssm = xBC[..., :s1].reshape(batch, seq_len, self.nheads, self.headdim)
        B = xBC[..., s1:s2].reshape(batch, seq_len, self.ngroups, self.d_state)
        C = xBC[..., s2:].reshape(batch, seq_len, self.ngroups, self.d_state)

        # 4. dt + A
        dt = jax.nn.softplus(dt + self.dt_bias[None, None, :])
        A = -jnp.exp(self.A_log.astype(jnp.float32))

        # Cast to float32 for the reference SSD path
        x_f = x_ssm.astype(jnp.float32)
        dt_f = dt.astype(jnp.float32)
        B_f = B.astype(jnp.float32)
        C_f = C.astype(jnp.float32)

        # 6. Pad to chunk-aligned length
        pad = (self.chunk_size - seq_len % self.chunk_size) % self.chunk_size
        if pad > 0:
            x_f = jnp.pad(x_f, ((0, 0), (0, pad), (0, 0), (0, 0)))
            dt_f = jnp.pad(dt_f, ((0, 0), (0, pad), (0, 0)))
            B_f = jnp.pad(B_f, ((0, 0), (0, pad), (0, 0), (0, 0)))
            C_f = jnp.pad(C_f, ((0, 0), (0, pad), (0, 0), (0, 0)))

        # 7. SSD: discretize and compute
        X = x_f * dt_f[..., None]                         # x * dt
        dA = A[None, None, :] * dt_f                      # A * dt (negative)
        y = _ssd(X, dA, B_f, C_f, self.chunk_size)

        # 8. Trim padding + skip connection
        y = y[:, :seq_len]
        y = y + x_ssm.astype(jnp.float32) * self.D[None, None, :, None]

        # 9. Reshape + gated RMSNorm
        y = y.reshape(batch, seq_len, self.d_inner)
        y = self.norm(y, z.astype(jnp.float32))

        return self.out_proj(y.astype(dtype))
