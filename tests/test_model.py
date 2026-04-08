import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from stj.config import BlockType, ModelConfig
from stj.models import Mamba2Mixer, MambaMixer, MoELayer, MultiHeadAttention, OLMoJax, STUMixer
from stj.models.blocks import ResidualBlock
from stj.train.optim import _build_mask


def _run_forward(block_type: BlockType, layer_block_types: list[BlockType] | None = None):
    # For mixed block types, set ratios that sum to n_heads=4
    kwargs = {}
    if block_type in (BlockType.attn_stu_mamba,):
        kwargs.update(attn_ratio=2.0, stu_ratio=1.0, mamba_ratio=1.0)
    elif block_type in (BlockType.attn_stu, BlockType.attn_mamba, BlockType.stu_mamba):
        kwargs.update(attn_ratio=2.0, stu_ratio=2.0, mamba_ratio=2.0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2 if layer_block_types is None else len(layer_block_types),
        n_heads=4,
        max_sequence_length=8,
        block_type=block_type,
        layer_block_types=layer_block_types or [],
        stu_num_eigh=4,
        mamba_expand=2,
        **kwargs,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)


def test_forward_attn():
    _run_forward(BlockType.attn)


def test_forward_stu_mamba_mix():
    _run_forward(BlockType.attn_stu_mamba)


def test_forward_alternating_full_layer_blocks():
    _run_forward(BlockType.attn, [BlockType.attn, BlockType.stu, BlockType.attn, BlockType.mamba])


def test_layer_block_types_build_expected_mixers():
    cfg = ModelConfig(
        d_model=32,
        n_layers=3,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn,
        layer_block_types=[BlockType.attn, BlockType.stu, BlockType.mamba],
        stu_num_eigh=4,
        mamba_expand=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))

    assert isinstance(model.blocks[0], ResidualBlock)
    assert isinstance(model.blocks[0].mixer, MultiHeadAttention)
    assert isinstance(model.blocks[1], ResidualBlock)
    assert isinstance(model.blocks[1].mixer, STUMixer)
    assert isinstance(model.blocks[2], ResidualBlock)
    assert isinstance(model.blocks[2].mixer, MambaMixer)


def test_layer_block_types_must_match_n_layers():
    cfg = ModelConfig(n_layers=3, layer_block_types=[BlockType.attn, BlockType.stu])

    with pytest.raises(ValueError, match="expected 3, got 2"):
        cfg.resolved_block_types()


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


def test_forward_attn_moe():
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn,
        moe_num_experts=4,
        moe_top_k=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)
    assert "moe_aux_loss" in output
    assert output["moe_aux_loss"].shape == ()
    assert float(output["moe_aux_loss"]) > 0.0


def test_forward_multihead_moe():
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn_stu_mamba,
        attn_ratio=2.0,
        stu_ratio=1.0,
        mamba_ratio=1.0,
        stu_num_eigh=4,
        mamba_expand=2,
        moe_num_experts=4,
        moe_top_k=2,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert output["logits"].shape == (2, 8, cfg.vocab_size)
    assert "moe_aux_loss" in output


def test_moe_layer_standalone():
    cfg = ModelConfig(
        d_model=32,
        mlp_ratio=4.0,
        moe_num_experts=4,
        moe_top_k=2,
    )
    moe = MoELayer(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 8, 32))
    y = moe(x)
    assert y.shape == x.shape
    assert float(moe.aux_loss[...]) > 0.0


def test_no_moe_when_experts_is_one():
    """With moe_num_experts=1, model should not return moe_aux_loss."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_sequence_length=8,
        block_type=BlockType.attn,
        moe_num_experts=1,
    )
    model = OLMoJax(cfg, rngs=nnx.Rngs(0))
    input_ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8) % cfg.vocab_size
    output = model(input_ids, deterministic=True)
    assert "moe_aux_loss" not in output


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
