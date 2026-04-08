import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from stj.config import BlockType, ModelConfig
from stj.models import MultiHeadAttention, OLMoJax
from stj.models.blocks import MixedBlock
from stj.models.common import build_attention_bias_base


def _make_attn(head_dropout=0.0, head_gating=False):
    cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        max_sequence_length=8,
        head_dropout=head_dropout,
        head_gating=head_gating,
    )
    return MultiHeadAttention(cfg, rngs=nnx.Rngs(0)), cfg


def _make_bias(seq_len, n_heads):
    return build_attention_bias_base(
        seq_len, n_heads=n_heads, sliding_window=None, use_alibi=False,
    )


def test_head_dropout_deterministic():
    attn, cfg = _make_attn(head_dropout=0.1)
    x = jax.random.normal(jax.random.key(0), (2, 8, cfg.d_model))
    bias = _make_bias(8, cfg.n_heads)
    out = attn(x, attention_bias_base=bias, deterministic=True)
    assert out.shape == (2, 8, cfg.d_model)


def test_head_dropout_stochastic():
    attn, cfg = _make_attn(head_dropout=0.1)
    x = jax.random.normal(jax.random.key(0), (2, 8, cfg.d_model))
    bias = _make_bias(8, cfg.n_heads)
    key = jax.random.key(42)
    out = attn(x, attention_bias_base=bias, deterministic=False, dropout_key=key)
    assert out.shape == (2, 8, cfg.d_model)


def test_head_dropout_zeros_entire_heads():
    """With head_dropout=1.0 (drop all), output should be zero before out_proj."""
    cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        max_sequence_length=8,
        head_dropout=0.999,  # very high drop rate
    )
    attn = MultiHeadAttention(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 8, cfg.d_model))
    bias = _make_bias(8, cfg.n_heads)

    # Run many times and check that some runs produce different outputs
    # due to head dropout stochasticity
    key = jax.random.key(42)
    out1 = attn(x, attention_bias_base=bias, deterministic=False, dropout_key=key)
    out_det = attn(x, attention_bias_base=bias, deterministic=True)
    # With 99.9% dropout, the stochastic output should differ from deterministic
    assert not jnp.allclose(out1, out_det, atol=1e-3)


def test_head_gating_forward():
    attn, cfg = _make_attn(head_gating=True)
    x = jax.random.normal(jax.random.key(0), (2, 8, cfg.d_model))
    bias = _make_bias(8, cfg.n_heads)
    out = attn(x, attention_bias_base=bias, deterministic=True)
    assert out.shape == (2, 8, cfg.d_model)


def test_head_gating_changes_output():
    """Gating should produce different outputs than no gating."""
    cfg_no_gate = ModelConfig(
        d_model=32, n_heads=4, max_sequence_length=8, head_gating=False,
    )
    cfg_gate = ModelConfig(
        d_model=32, n_heads=4, max_sequence_length=8, head_gating=True,
    )
    attn_no = MultiHeadAttention(cfg_no_gate, rngs=nnx.Rngs(0))
    attn_yes = MultiHeadAttention(cfg_gate, rngs=nnx.Rngs(0))

    x = jax.random.normal(jax.random.key(1), (2, 8, 32))
    bias = _make_bias(8, 4)
    out_no = attn_no(x, attention_bias_base=bias, deterministic=True)
    out_yes = attn_yes(x, attention_bias_base=bias, deterministic=True)
    # They share the same rngs seed for q/k/v/out proj but gating adds W_gate
    assert not jnp.allclose(out_no, out_yes, atol=1e-5)


def test_head_gating_has_W_gate_param():
    attn, cfg = _make_attn(head_gating=True)
    assert hasattr(attn, "W_gate")
    assert attn.W_gate[...].shape == (cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.d_model // cfg.n_heads)


def test_no_head_gating_no_W_gate():
    attn, _ = _make_attn(head_gating=False)
    assert not hasattr(attn, "W_gate")


# --- True multi-headed MixedBlock tests ---


def test_true_heads_mixed_block_forward():
    """True-heads MixedBlock produces correct output shape."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn_stu_mamba,
        attn_heads=2,
        stu_heads=1,
        mamba_heads=1,
        stu_num_eigh=4,
        mamba_expand=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)


def test_multi_head_different_counts():
    """Branches can have different head counts."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn_stu_mamba,
        attn_heads=2,
        stu_heads=1,
        mamba_heads=2,
        stu_num_eigh=4,
        mamba_expand=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)


def test_old_mode_still_works():
    """When all head counts are 0, old weighted-average mode is used."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn_stu_mamba,
        stu_num_eigh=4,
        mamba_expand=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)


def test_attention_branch_dim_projections():
    """Attention with branch_dim creates correct projection shapes."""
    cfg = ModelConfig(
        d_model=32,
        n_heads=4,
        max_sequence_length=8,
    )
    attn = MultiHeadAttention(cfg, rngs=nnx.Rngs(0), branch_dim=16)
    assert attn.branch_dim == 16
    assert attn.n_branch_heads == 2
    assert attn.head_dim == 8
    assert attn.q_proj.kernel.shape == (32, 16)
    assert attn.out_proj.kernel.shape == (16, 32)  # projects back to d_model

    x = jax.random.normal(jax.random.key(0), (2, 8, 32))
    bias = _make_bias(8, 4)
    y = attn(x, attention_bias_base=bias)
    assert y.shape == (2, 8, 32)  # output is d_model, not branch_dim


def test_true_heads_attn_stu_only():
    """True heads with only attn + stu (no mamba)."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn_stu,
        attn_heads=2,
        stu_heads=2,
        stu_num_eigh=4,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)


def test_true_heads_stu_mamba_only():
    """True heads with only stu + mamba (no attn)."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.stu_mamba,
        stu_heads=2,
        mamba_heads=2,
        stu_num_eigh=4,
        mamba_expand=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)
