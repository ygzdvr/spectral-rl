import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from stj.config import BlockType, ModelConfig
from stj.models import Mamba2Mixer, OLMoJax
from stj.train.optim import _build_mask


def _run_forward(block_type: BlockType):
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=block_type,
        stu_num_eigh=4,
        mamba_expand=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)


def test_forward_attn():
    _run_forward(BlockType.attn)


def test_forward_stu_mamba_mix():
    _run_forward(BlockType.attn_stu_mamba)


def test_forward_attn_with_remat():
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0), remat_mode="full")
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)


def test_mamba2_grouped_heads_forward():
    cfg = ModelConfig(
        d_model=32,
        mamba_expand=2,
        mamba_headdim=16,
        mamba_ngroups=2,
        mamba_version=2,
    )
    model = Mamba2Mixer(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 8, cfg.d_model))
    y = model(x)
    assert y.shape == x.shape


def test_mamba2_requires_even_head_group_partition():
    cfg = ModelConfig(
        d_model=32,
        mamba_expand=2,
        mamba_headdim=16,
        mamba_ngroups=3,
        mamba_version=2,
    )
    with pytest.raises(AssertionError, match="nheads=4 must be divisible by ngroups=3"):
        Mamba2Mixer(cfg, rngs=nnx.Rngs(0))


def test_optimizer_mask_skips_mamba_ssm_params():
    cfg = ModelConfig(d_model=32, mamba_expand=2)
    model = Mamba2Mixer(cfg, rngs=nnx.Rngs(0))
    mask = _build_mask(nnx.state(model, nnx.Param), (), type("Cfg", (), {
        "decay_norm_and_bias": False,
        "decay_embeddings": False,
    })())

    assert mask["A_log"] is False
    assert mask["D"] is False
    assert mask["dt_bias"] is False
