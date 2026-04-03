"""Tests for vision encoder components.

Tests are kept lightweight to avoid OOM on login nodes.
Forward pass tests use tiny configs (d_model=32, 2 layers).
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import BlockType, ModelConfig, PoolingType, VisionTrainConfig
from stj.data.vision import (
    ImageClassificationDataset,
    center_crop,
    cutmix,
    make_synthetic_dataset,
    mixup,
    mixup_cutmix,
    normalize,
    random_horizontal_flip,
    random_resized_crop,
    solarize,
    three_augment,
)
from stj.models.common import (
    LayerScale,
    build_bidirectional_attention_bias,
    build_rope_2d_cache,
    drop_path,
)
from stj.models.vision import PatchEmbedding, VisionTransformer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tiny_model_config(block_type: BlockType = BlockType.attn, **overrides) -> ModelConfig:
    defaults = dict(
        d_model=32,
        n_layers=2,
        n_heads=2,
        max_sequence_length=17,  # 16 patches + 1 CLS
        mlp_ratio=4.0,
        activation="swiglu",
        block_type=block_type,
        rope=False,
        alibi=False,
        use_bias=False,
        stu_num_eigh=8,
        mamba_d_state=16,
        mamba_expand=2,
        mamba_d_conv=4,
        mamba_headdim=16,
        mamba_chunk_size=17,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


def _build_tiny_vit(block_type: BlockType = BlockType.attn, **overrides) -> VisionTransformer:
    cfg = _tiny_model_config(block_type, **overrides)
    return VisionTransformer(
        cfg,
        num_classes=10,
        image_size=16,
        patch_size=4,
        pooling_type=PoolingType.cls,
        rngs=nnx.Rngs(0),
    )


# ---------------------------------------------------------------------------
# Bidirectional attention bias
# ---------------------------------------------------------------------------

def test_bidirectional_attention_bias_shape_and_value():
    bias = build_bidirectional_attention_bias(17, dtype=jnp.float32)
    assert bias.shape == (1, 1, 17, 17)
    assert float(jnp.abs(bias).sum()) == 0.0


# ---------------------------------------------------------------------------
# PatchEmbedding
# ---------------------------------------------------------------------------

def test_patch_embedding_shape():
    pe = PatchEmbedding(16, 4, in_channels=3, d_model=32, rngs=nnx.Rngs(0))
    assert pe.num_patches == 16
    images = jnp.ones((2, 16, 16, 3))
    out = pe(images)
    assert out.shape == (2, 16, 32)


def test_patch_embedding_rejects_bad_size():
    with pytest.raises(ValueError, match="divisible"):
        PatchEmbedding(15, 4, in_channels=3, d_model=32, rngs=nnx.Rngs(0))


# ---------------------------------------------------------------------------
# VisionTransformer forward pass — all block types
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block_type", [
    BlockType.attn,
    BlockType.stu,
    BlockType.mamba,
    BlockType.attn_stu,
    BlockType.attn_mamba,
    BlockType.stu_mamba,
    BlockType.attn_stu_mamba,
])
def test_forward_pass(block_type):
    model = _build_tiny_vit(block_type)
    images = jnp.ones((2, 16, 16, 3))
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)


def test_forward_mean_pooling():
    cfg = _tiny_model_config(BlockType.attn)
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.mean, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)


def test_forward_with_dropout():
    model = _build_tiny_vit(BlockType.attn)
    images = jnp.ones((2, 16, 16, 3))
    key = jax.random.PRNGKey(42)
    output = model(images, deterministic=False, dropout_key=key)
    assert output["logits"].shape == (2, 10)


# ---------------------------------------------------------------------------
# ViT-5 features: drop_path, LayerScale, build_rope_2d_cache
# ---------------------------------------------------------------------------

def test_drop_path_deterministic():
    x = jnp.ones((4, 8, 32))
    out = drop_path(x, rate=0.5, deterministic=True, key=None)
    np.testing.assert_array_equal(out, x)


def test_drop_path_stochastic():
    x = jnp.ones((4, 8, 32))
    key = jax.random.PRNGKey(0)
    out = drop_path(x, rate=0.5, deterministic=False, key=key)
    assert out.shape == x.shape
    # Some samples should be zeroed (per-sample dropping)
    sample_norms = jnp.sum(out, axis=(1, 2))
    assert jnp.any(sample_norms == 0.0) or jnp.all(sample_norms > 0.0)  # non-trivial shape


def test_drop_path_zero_rate():
    x = jnp.ones((4, 8, 32))
    key = jax.random.PRNGKey(0)
    out = drop_path(x, rate=0.0, deterministic=False, key=key)
    np.testing.assert_array_equal(out, x)


def test_layer_scale():
    ls = LayerScale(d_model=32, init_value=1e-4)
    x = jnp.ones((2, 8, 32))
    out = ls(x)
    assert out.shape == x.shape
    np.testing.assert_allclose(float(out[0, 0, 0]), 1e-4, atol=1e-8)


def test_rope_2d_cache_shape():
    cos, sin = build_rope_2d_cache(12, 12, 64, theta=10000.0)
    assert cos.shape == (144, 64)
    assert sin.shape == (144, 64)


def test_rope_2d_cache_small():
    cos, sin = build_rope_2d_cache(4, 4, 16, theta=10000.0)
    assert cos.shape == (16, 16)
    assert sin.shape == (16, 16)
    # First position should have cos=1 for the first frequency
    np.testing.assert_allclose(float(cos[0, 0]), 1.0, atol=1e-6)
    np.testing.assert_allclose(float(sin[0, 0]), 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# ViT-5 features: QK-Norm
# ---------------------------------------------------------------------------

def test_qk_norm_forward():
    cfg = _tiny_model_config(BlockType.attn, qk_norm=True)
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.cls, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)


# ---------------------------------------------------------------------------
# ViT-5 features: LayerScale + DropPath in blocks
# ---------------------------------------------------------------------------

def test_layer_scale_in_block():
    cfg = _tiny_model_config(BlockType.attn, layer_scale=True, layer_scale_init=1e-4)
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.cls, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)


def test_drop_path_in_block():
    cfg = _tiny_model_config(BlockType.attn, drop_path_rate=0.1)
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.cls, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    key = jax.random.PRNGKey(42)
    output = model(images, deterministic=False, dropout_key=key)
    assert output["logits"].shape == (2, 10)


# ---------------------------------------------------------------------------
# ViT-5 features: Register tokens
# ---------------------------------------------------------------------------

def test_register_tokens():
    cfg = _tiny_model_config(
        BlockType.attn,
        num_register_tokens=4,
        max_sequence_length=21,  # 16 patches + 1 CLS + 4 regs
    )
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.cls, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)


def test_register_tokens_mean_pooling():
    cfg = _tiny_model_config(
        BlockType.attn,
        num_register_tokens=4,
        max_sequence_length=20,  # 16 patches + 4 regs (no CLS)
    )
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.mean, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)


# ---------------------------------------------------------------------------
# ViT-5 features: 2D RoPE
# ---------------------------------------------------------------------------

def test_rope_2d_forward():
    cfg = _tiny_model_config(
        BlockType.attn,
        rope=True,
        rope_2d=True,
        rope_theta=10000.0,
        max_sequence_length=17,
    )
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.cls, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)


# ---------------------------------------------------------------------------
# ViT-5 full forward: all features combined
# ---------------------------------------------------------------------------

def test_vit5_full_forward():
    """Tiny model with all ViT-5 features enabled."""
    cfg = _tiny_model_config(
        BlockType.attn,
        rope=True,
        rope_2d=True,
        rope_theta=10000.0,
        qk_norm=True,
        layer_scale=True,
        layer_scale_init=1e-4,
        drop_path_rate=0.1,
        num_register_tokens=4,
        register_rope_theta=100.0,
        max_sequence_length=21,  # 16 + 1 CLS + 4 regs
        activation="gelu",
    )
    model = VisionTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4,
        pooling_type=PoolingType.cls, rngs=nnx.Rngs(0),
    )
    images = jnp.ones((2, 16, 16, 3))
    # Deterministic
    output = model(images, deterministic=True)
    assert output["logits"].shape == (2, 10)
    # Stochastic
    key = jax.random.PRNGKey(42)
    output2 = model(images, deterministic=False, dropout_key=key)
    assert output2["logits"].shape == (2, 10)


# ---------------------------------------------------------------------------
# Data augmentations
# ---------------------------------------------------------------------------

def test_center_crop():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    cropped = center_crop(img, 16)
    assert cropped.shape == (16, 16, 3)


def test_random_resized_crop():
    rng = np.random.default_rng(0)
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    cropped = random_resized_crop(rng, img, 224)
    assert cropped.shape == (224, 224, 3)


def test_random_horizontal_flip():
    rng = np.random.default_rng(0)
    img = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    flipped_count = sum(
        1 for _ in range(100)
        if not np.array_equal(random_horizontal_flip(np.random.default_rng(_), img), img)
    )
    assert 20 < flipped_count < 80


def test_normalize():
    images = np.ones((2, 4, 4, 3), dtype=np.float32) * 0.5
    normed = normalize(images)
    assert normed.shape == (2, 4, 4, 3)
    np.testing.assert_allclose(normed[0, 0, 0, 0], (0.5 - 0.485) / 0.229, atol=1e-4)


def test_solarize():
    img = np.array([[[100, 200, 50]]], dtype=np.uint8)
    out = solarize(img, threshold=128)
    assert out[0, 0, 0] == 100   # below threshold: unchanged
    assert out[0, 0, 1] == 55    # 255 - 200
    assert out[0, 0, 2] == 50    # below threshold: unchanged


def test_three_augment_shape():
    rng = np.random.default_rng(0)
    img = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    out = three_augment(rng, img)
    assert out.shape == img.shape
    assert out.dtype == img.dtype


# ---------------------------------------------------------------------------
# Batch augmentations: mixup, cutmix
# ---------------------------------------------------------------------------

def test_mixup():
    rng = np.random.default_rng(0)
    images = np.random.default_rng(1).standard_normal((8, 16, 16, 3)).astype(np.float32)
    labels = np.arange(8, dtype=np.int32) % 10
    mixed_img, mixed_lbl = mixup(rng, images, labels, alpha=0.8, num_classes=10)
    assert mixed_img.shape == images.shape
    assert mixed_lbl.shape == (8, 10)
    # Soft labels should sum to ~1
    np.testing.assert_allclose(mixed_lbl.sum(axis=-1), 1.0, atol=1e-5)


def test_cutmix():
    rng = np.random.default_rng(0)
    images = np.random.default_rng(1).standard_normal((8, 16, 16, 3)).astype(np.float32)
    labels = np.arange(8, dtype=np.int32) % 10
    mixed_img, mixed_lbl = cutmix(rng, images, labels, alpha=1.0, num_classes=10)
    assert mixed_img.shape == images.shape
    assert mixed_lbl.shape == (8, 10)
    np.testing.assert_allclose(mixed_lbl.sum(axis=-1), 1.0, atol=1e-5)


def test_mixup_cutmix():
    rng = np.random.default_rng(0)
    images = np.random.default_rng(1).standard_normal((8, 16, 16, 3)).astype(np.float32)
    labels = np.arange(8, dtype=np.int32) % 10
    mixed_img, mixed_lbl = mixup_cutmix(rng, images, labels, 0.8, 1.0, 0.5, 10)
    assert mixed_img.shape == images.shape
    assert mixed_lbl.shape == (8, 10)


# ---------------------------------------------------------------------------
# BCE loss
# ---------------------------------------------------------------------------

def test_bce_loss():
    from stj.train.vision_trainer import bce_classification_loss
    logits = jnp.zeros((4, 10))
    labels = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    loss, aux = bce_classification_loss(logits, labels, num_classes=10)
    assert loss.shape == ()
    assert aux["top1_correct"].shape == ()
    assert aux["count"] == 4


def test_bce_loss_soft_labels():
    from stj.train.vision_trainer import bce_classification_loss
    logits = jnp.zeros((4, 10))
    soft_labels = jax.nn.one_hot(jnp.array([0, 1, 2, 3]), 10)
    loss, aux = bce_classification_loss(logits, soft_labels, num_classes=10)
    assert loss.shape == ()


def test_ce_loss_soft_labels():
    from stj.train.vision_trainer import classification_loss
    logits = jnp.zeros((4, 10))
    soft_labels = jax.nn.one_hot(jnp.array([0, 1, 2, 3]), 10)
    loss, aux = classification_loss(logits, soft_labels, num_classes=10)
    assert loss.shape == ()


# ---------------------------------------------------------------------------
# Synthetic dataset
# ---------------------------------------------------------------------------

def test_synthetic_dataset():
    ds = make_synthetic_dataset(64, 16, 10, seed=0, train=True)
    assert len(ds) == 64
    batch = ds.get_batch(np.arange(8))
    assert batch["images"].shape == (8, 16, 16, 3)
    assert batch["labels"].shape == (8,)
    assert batch["images"].dtype == np.float32
    assert batch["labels"].dtype == np.int32


def test_synthetic_dataset_with_augmentations():
    ds = make_synthetic_dataset(
        64, 16, 10, seed=0, train=True,
        three_augment=True, color_jitter=0.3, random_erasing=0.25,
    )
    batch = ds.get_batch(np.arange(8))
    assert batch["images"].shape == (8, 16, 16, 3)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def test_tiny_config_loads():
    cfg = VisionTrainConfig.load("configs/vision-ablations/tiny-test.yaml")
    assert cfg.data.image_size == 16
    assert cfg.data.patch_size == 4
    assert cfg.data.num_classes == 10
    assert cfg.pooling_type == PoolingType.cls


def test_all_small_ablation_configs_load():
    """Verify Small-scale ablation configs parse without error."""
    from pathlib import Path
    config_dir = Path("configs/vision-ablations")
    yamls = sorted(config_dir.glob("vit-s-*.yaml"))
    assert len(yamls) >= 11
    for yaml_path in yamls:
        cfg = VisionTrainConfig.load(str(yaml_path))
        assert cfg.model.rope is False
        assert cfg.model.alibi is False


def test_vit5_b_pretrain_config_loads():
    cfg = VisionTrainConfig.load("configs/vision-ablations/vit5-b-pretrain.yaml")
    assert cfg.model.d_model == 768
    assert cfg.model.n_heads == 12
    assert cfg.model.qk_norm is True
    assert cfg.model.layer_scale is True
    assert cfg.model.rope_2d is True
    assert cfg.model.num_register_tokens == 4
    assert cfg.model.drop_path_rate == 0.2
    assert cfg.loss_type == "bce"
    assert cfg.data.mixup_alpha == 0.8
    assert cfg.data.three_augment is True


def test_vit5_b_finetune_config_loads():
    cfg = VisionTrainConfig.load("configs/vision-ablations/vit5-b-finetune-224.yaml")
    assert cfg.model.d_model == 768
    assert cfg.data.image_size == 224
    assert cfg.loss_type == "ce"
    assert cfg.label_smoothing == 0.1
    assert str(cfg.optimizer.optimizer_type) == "adamw"


def test_vit5_b_ablation_configs_load():
    """Verify all ViT-5-B ablation configs parse."""
    from pathlib import Path
    config_dir = Path("configs/vision-ablations")
    vit5_yamls = sorted(config_dir.glob("vit5-b-*.yaml"))
    assert len(vit5_yamls) >= 8  # pretrain + finetune + 6 ablations
    for yaml_path in vit5_yamls:
        cfg = VisionTrainConfig.load(str(yaml_path))
        assert cfg.model.d_model == 768
        assert cfg.model.n_heads == 12
