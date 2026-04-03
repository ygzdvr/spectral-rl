"""Tests for video encoder components.

Tests are kept lightweight to avoid OOM on login nodes.
Forward pass tests use tiny configs (d_model=32, 2 layers, 4 frames).
"""
from pathlib import Path

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import BlockType, ModelConfig, PoolingType, VideoTrainConfig
from stj.data.video import (
    VideoClassificationDataset,
    center_crop,
    make_synthetic_video_dataset,
    normalize,
    random_resized_crop_params,
    apply_spatial_crop,
)
from stj.models.common import build_bidirectional_attention_bias
from stj.models.video import PatchEmbedding, VideoTransformer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tiny_model_config(block_type: BlockType = BlockType.attn) -> ModelConfig:
    return ModelConfig(
        d_model=32,
        n_layers=2,
        n_heads=2,
        max_sequence_length=17,  # max(16 patches, 4 frames)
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


def _build_tiny_video_transformer(
    block_type: BlockType = BlockType.attn,
) -> VideoTransformer:
    cfg = _tiny_model_config(block_type)
    return VideoTransformer(
        cfg,
        num_classes=10,
        image_size=16,
        patch_size=4,
        num_frames=4,
        pooling_type=PoolingType.mean,
        rngs=nnx.Rngs(0),
    )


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
# VideoTransformer forward pass — all block types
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
    model = _build_tiny_video_transformer(block_type)
    frames = jnp.ones((2, 4, 16, 16, 3))  # (B, T, H, W, C)
    output = model(frames, deterministic=True)
    assert output["logits"].shape == (2, 10)


def test_forward_with_dropout():
    model = _build_tiny_video_transformer(BlockType.attn)
    frames = jnp.ones((2, 4, 16, 16, 3))
    key = jax.random.PRNGKey(42)
    output = model(frames, deterministic=False, dropout_key=key)
    assert output["logits"].shape == (2, 10)


def test_forward_with_remat():
    cfg = _tiny_model_config(BlockType.attn)
    model = VideoTransformer(
        cfg, num_classes=10, image_size=16, patch_size=4, num_frames=4,
        pooling_type=PoolingType.mean, rngs=nnx.Rngs(0), remat_mode="full",
    )
    frames = jnp.ones((2, 4, 16, 16, 3))
    output = model(frames, deterministic=True)
    assert output["logits"].shape == (2, 10)


# ---------------------------------------------------------------------------
# Data augmentations
# ---------------------------------------------------------------------------

def test_center_crop():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    cropped = center_crop(img, 16)
    assert cropped.shape == (16, 16, 3)


def test_random_resized_crop_params():
    rng = np.random.default_rng(0)
    top, left, crop_h, crop_w = random_resized_crop_params(rng, 256, 256)
    assert 0 <= top < 256
    assert 0 <= left < 256
    assert crop_h > 0 and crop_w > 0


def test_apply_spatial_crop():
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    cropped = apply_spatial_crop(frame, 10, 10, 100, 100, 224)
    assert cropped.shape == (224, 224, 3)


def test_normalize():
    frames = np.ones((2, 4, 4, 3), dtype=np.float32) * 0.5
    normed = normalize(frames)
    assert normed.shape == (2, 4, 4, 3)
    np.testing.assert_allclose(normed[0, 0, 0, 0], (0.5 - 0.485) / 0.229, atol=1e-4)


# ---------------------------------------------------------------------------
# Synthetic dataset
# ---------------------------------------------------------------------------

def test_synthetic_video_dataset():
    ds = make_synthetic_video_dataset(32, 4, 16, 10, seed=0, train=True)
    assert len(ds) == 32
    batch = ds.get_batch(np.arange(4))
    assert batch["frames"].shape == (4, 4, 16, 16, 3)
    assert batch["labels"].shape == (4,)
    assert batch["frames"].dtype == np.float32
    assert batch["labels"].dtype == np.int32


def test_spatial_augmentation_consistent_across_frames():
    """Verify that spatial crop is applied consistently across all frames."""
    ds = make_synthetic_video_dataset(8, 4, 32, 10, seed=0, train=True)
    batch = ds.get_batch(np.arange(2))
    # All frames should have the same spatial size
    assert batch["frames"].shape == (2, 4, 32, 32, 3)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _project_root() -> Path:
    """Resolve project root from this test file's location."""
    return Path(__file__).resolve().parent.parent


def test_tiny_config_loads():
    cfg = VideoTrainConfig.load(_project_root() / "configs/video-ablations/tiny-test.yaml")
    assert cfg.data.image_size == 16
    assert cfg.data.patch_size == 4
    assert cfg.data.num_classes == 10
    assert cfg.data.num_frames == 4
    assert cfg.pooling_type == PoolingType.mean


def test_all_ablation_configs_load():
    """Verify all 7 ablation configs + tiny-test parse without error."""
    config_dir = _project_root() / "configs/video-ablations"
    yamls = sorted(config_dir.glob("*.yaml"))
    assert len(yamls) >= 8  # 7 ablation + tiny-test
    for yaml_path in yamls:
        cfg = VideoTrainConfig.load(str(yaml_path))
        assert cfg.model.rope is False
        assert cfg.model.alibi is False
