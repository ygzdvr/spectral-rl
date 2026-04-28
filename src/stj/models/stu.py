from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from stj.config import ModelConfig

from .common import Dense


def load_filter_bank(path: str | Path, *, expected_L: int, expected_F: int) -> jax.Array:
    """Load a pre-built filter bank .npz produced by analysis/dmd_stu_init.py.

    Validates shape against the model config:
      - bank.shape[0] must equal max_sequence_length (L).
      - bank.shape[1] must equal stu_num_eigh (F).

    Hard-fails on mismatch — silently using a wrong bank would mask init
    bugs in the most expensive way (only visible at convergence time).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"stu_filter_bank_path not found: {p}")
    d = np.load(p, allow_pickle=True)
    if "bank" not in d.files:
        raise KeyError(
            f"{p} has no 'bank' field (got {sorted(d.files)}); expected an "
            f"output of analysis/dmd_stu_init.py."
        )
    bank = np.asarray(d["bank"])
    if bank.ndim != 2:
        raise ValueError(f"bank must be 2-D (L, F); got shape {bank.shape}")
    if bank.shape[0] != expected_L:
        raise ValueError(
            f"Bank L mismatch: bank.shape[0]={bank.shape[0]} but "
            f"max_sequence_length={expected_L}."
        )
    if bank.shape[1] != expected_F:
        raise ValueError(
            f"Bank F mismatch: bank.shape[1]={bank.shape[1]} but "
            f"stu_num_eigh={expected_F}. Either rebuild the bank with "
            f"H·(1+2q) == stu_num_eigh, or change stu_num_eigh in the config."
        )
    return jnp.asarray(bank.astype(np.float32))


def nearest_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << int(math.ceil(math.log2(n)))


def get_hankel(seq_len: int, use_hankel_L: bool = False) -> jax.Array:
    entries = jnp.arange(1, seq_len + 1, dtype=jnp.float32)
    i_plus_j = entries[:, None] + entries[None, :]
    if use_hankel_L:
        sign = jnp.power(-1.0, i_plus_j - 2.0) + 1.0
        denom = (i_plus_j + 3.0) * (i_plus_j - 1.0) * (i_plus_j + 1.0)
        return sign * (8.0 / denom)
    return 2.0 / (i_plus_j**3 - i_plus_j)


def get_spectral_filters(seq_len: int, num_eigh: int, use_hankel_L: bool = False) -> jax.Array:
    hankel = get_hankel(seq_len, use_hankel_L=use_hankel_L)
    sigma, phi = jnp.linalg.eigh(hankel)
    sigma = sigma[-num_eigh:]
    phi = phi[:, -num_eigh:]
    phi = phi * jnp.power(jnp.maximum(sigma, 1e-8), 0.25)
    return phi.astype(jnp.float32)


def fft_convolve(x: jax.Array, filters: jax.Array) -> jax.Array:
    seq_len = x.shape[1]
    fft_size = nearest_power_of_two(2 * seq_len - 1)
    x_f = jnp.fft.rfft(x.astype(jnp.float32), n=fft_size, axis=1)
    f_f = jnp.fft.rfft(filters.astype(jnp.float32), n=fft_size, axis=0)
    y_f = x_f * f_f[None, :, :]
    y = jnp.fft.irfft(y_f, n=fft_size, axis=1)
    return y[:, :seq_len, :]


def fft_convolve_basis(x: jax.Array, phi: jax.Array) -> jax.Array:
    seq_len = x.shape[1]
    fft_size = nearest_power_of_two(2 * seq_len - 1)
    x_f = jnp.fft.rfft(x.astype(jnp.float32), n=fft_size, axis=1)
    phi_f = jnp.fft.rfft(phi.astype(jnp.float32), n=fft_size, axis=0)
    y_f = x_f[:, :, None, :] * phi_f[None, :, :, None]
    y = jnp.fft.irfft(y_f, n=fft_size, axis=1)
    return y[:, :seq_len, :, :]


class STUMixer(nnx.Module):
    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs, branch_dim: int | None = None):
        self.config = config
        self._use_branch = branch_dim is not None
        self.branch_dim = branch_dim if branch_dim is not None else config.d_model
        if config.stu_filter_bank_path is not None:
            self.phi = load_filter_bank(
                config.stu_filter_bank_path,
                expected_L=config.max_sequence_length,
                expected_F=config.stu_num_eigh,
            )
        else:
            self.phi = get_spectral_filters(
                config.max_sequence_length,
                config.stu_num_eigh,
                use_hankel_L=config.stu_use_hankel_L,
            )
        if config.stu_use_approx:
            self.input_proj = Dense(config.d_model, self.branch_dim, use_bias=False, rngs=rngs)
            self.filter_proj = nnx.Param(
                jax.random.normal(rngs.params(), (config.stu_num_eigh, self.branch_dim)) / math.sqrt(self.branch_dim)
            )
            self.full_mix = None
        else:
            if self._use_branch:
                self.input_proj = Dense(config.d_model, self.branch_dim, use_bias=False, rngs=rngs)
            else:
                self.input_proj = None
            self.filter_proj = None
            self.full_mix = nnx.Param(
                jax.random.normal(
                    rngs.params(), (config.stu_num_eigh, self.branch_dim, self.branch_dim)
                )
                / math.sqrt(self.branch_dim)
            )
        self.out_proj = Dense(self.branch_dim, self.branch_dim, use_bias=config.use_bias, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        seq_len = x.shape[1]
        phi = self.phi[:seq_len]
        if self.config.stu_use_approx:
            inputs = self.input_proj(x)
            filters = jnp.einsum("tk,kd->td", phi, self.filter_proj)
            mixed = fft_convolve(inputs, filters)
        else:
            inputs = self.input_proj(x) if self.input_proj is not None else x
            basis = fft_convolve_basis(inputs, phi)
            mixed = jnp.einsum("btkc,kco->bto", basis, self.full_mix)
        return self.out_proj(mixed.astype(x.dtype))

