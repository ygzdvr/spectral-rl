"""Factorized Video Transformer for video classification.

Architecture follows TRecViT/TimeSformer factorized design:
  1. Embed patches per frame
  2. Add spatial + temporal positional embeddings
  3. For each layer: temporal mixing -> spatial mixing (same block type)
  4. Pool over time and space -> classification head

Reuses existing BlockFactory infrastructure so all block types
(attn, stu, mamba, and their mixtures) work out of the box.
"""
from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig, PoolingType, dtype_from_name

from .blocks import BlockFactory
from .common import Dense, RMSNorm, build_bidirectional_attention_bias, dropout
from .moe import MoEAuxLoss


class PatchEmbedding(nnx.Module):
    """Project image patches to d_model embeddings."""

    def __init__(self, image_size: int, patch_size: int, in_channels: int, d_model: int, *, rngs: nnx.Rngs):
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size})")
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        patch_dim = patch_size * patch_size * in_channels
        self.proj = Dense(patch_dim, d_model, use_bias=False, rngs=rngs)

    def __call__(self, images: jax.Array) -> jax.Array:
        """images: (B, H, W, C) -> (B, num_patches, d_model)"""
        B, H, W, C = images.shape
        p = self.patch_size
        x = images.reshape(B, H // p, p, W // p, p, C)
        x = x.transpose(0, 1, 3, 2, 4, 5)  # (B, H//p, W//p, p, p, C)
        x = x.reshape(B, self.num_patches, -1)  # (B, N, p*p*C)
        return self.proj(x)


class VideoTransformer(nnx.Module):
    """Factorized spatiotemporal video encoder.

    Each layer applies temporal mixing (across frames at same spatial position)
    followed by spatial mixing (across patches within each frame). Both use the
    same block type, determined by config.block_type / config.layer_block_types.
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        num_classes: int,
        image_size: int,
        patch_size: int,
        num_frames: int,
        pooling_type: PoolingType = PoolingType.mean,
        rngs: nnx.Rngs,
        remat_mode: str = "none",
    ):
        self.config = config
        self.remat_mode = remat_mode
        self.pooling_type = pooling_type
        self.num_classes = num_classes
        self.num_frames = num_frames

        self.patch_embed = PatchEmbedding(
            image_size, patch_size, in_channels=3, d_model=config.d_model, rngs=rngs,
        )
        num_patches = self.patch_embed.num_patches
        self.num_patches = num_patches

        # Separate learned positional embeddings for spatial and temporal dims
        key_s = rngs.params()
        self.spatial_pos_embed = nnx.Param(
            jax.random.normal(key_s, (1, num_patches, config.d_model)) * 0.02
        )
        key_t = rngs.params()
        self.temporal_pos_embed = nnx.Param(
            jax.random.normal(key_t, (1, num_frames, config.d_model)) * 0.02
        )

        # Build one temporal block and one spatial block per layer (same block type)
        block_types = config.resolved_block_types()
        self.temporal_blocks = nnx.List(
            [BlockFactory.build(config, rngs=rngs, block_type=bt) for bt in block_types]
        )
        self.spatial_blocks = nnx.List(
            [BlockFactory.build(config, rngs=rngs, block_type=bt) for bt in block_types]
        )

        self.ln_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        # Classification head
        limit = 1.0 / math.sqrt(config.d_model)
        head_key = rngs.params()
        self.head_weight = nnx.Param(
            jax.random.uniform(head_key, (config.d_model, num_classes), minval=-limit, maxval=limit)
        )
        self.head_bias = nnx.Param(jnp.zeros((num_classes,)))

    def __call__(
        self,
        frames: jax.Array,
        *,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> dict[str, jax.Array]:
        """Forward pass.

        Args:
            frames: (B, T, H, W, C) video tensor
        Returns:
            dict with "logits" (B, num_classes) and optionally "moe_aux_loss"
        """
        B, T, H, W, C = frames.shape
        D = self.config.d_model
        N = self.num_patches

        # Embed patches per frame: (B*T, H, W, C) -> (B*T, N, D)
        x = self.patch_embed(frames.reshape(B * T, H, W, C))

        # Add spatial positional embeddings: broadcast over B*T
        x = x + self.spatial_pos_embed[...]  # (B*T, N, D)

        # Reshape to (B, T, N, D) and add temporal positional embeddings
        x = x.reshape(B, T, N, D)
        x = x + self.temporal_pos_embed[...][:, :T, None, :]  # broadcast over N

        x = dropout(x.reshape(B, T * N, D), self.config.embedding_dropout, deterministic, dropout_key)
        x = x.reshape(B, T, N, D)
        x = x.astype(dtype_from_name(self.config.compute_dtype))

        # Pre-compute bidirectional attention biases
        temporal_bias = build_bidirectional_attention_bias(T, dtype=x.dtype)
        spatial_bias = build_bidirectional_attention_bias(N, dtype=x.dtype)

        n_layers = self.config.n_layers
        block_keys = (
            jax.random.split(dropout_key, n_layers * 2) if dropout_key is not None
            else [None] * (n_layers * 2)
        )

        for layer_idx, (temporal_block, spatial_block) in enumerate(
            zip(self.temporal_blocks, self.spatial_blocks)
        ):
            t_key = block_keys[layer_idx * 2]
            s_key = block_keys[layer_idx * 2 + 1]

            # --- Temporal mixing: (B*N, T, D) ---
            xt = x.transpose(0, 2, 1, 3).reshape(B * N, T, D)
            if self.remat_mode == "full":
                def temporal_fn(xt, tb=temporal_block, tk=t_key):
                    return tb(
                        xt, rope_cache=None, attention_bias_base=temporal_bias,
                        deterministic=deterministic, dropout_key=tk,
                    )
                xt = jax.checkpoint(temporal_fn)(xt)
            else:
                xt = temporal_block(
                    xt, rope_cache=None, attention_bias_base=temporal_bias,
                    deterministic=deterministic, dropout_key=t_key,
                )
            x = xt.reshape(B, N, T, D).transpose(0, 2, 1, 3)  # (B, T, N, D)

            # --- Spatial mixing: (B*T, N, D) ---
            xs = x.reshape(B * T, N, D)
            if self.remat_mode == "full":
                def spatial_fn(xs, sb=spatial_block, sk=s_key):
                    return sb(
                        xs, rope_cache=None, attention_bias_base=spatial_bias,
                        deterministic=deterministic, dropout_key=sk,
                    )
                xs = jax.checkpoint(spatial_fn)(xs)
            else:
                xs = spatial_block(
                    xs, rope_cache=None, attention_bias_base=spatial_bias,
                    deterministic=deterministic, dropout_key=s_key,
                )
            x = xs.reshape(B, T, N, D)

        x = self.ln_f(x)
        x = x.astype(jnp.float32)

        # Pool over time and space
        x = x.mean(axis=(1, 2))  # (B, D)

        # Classification head
        logits = x @ self.head_weight[...] + self.head_bias[...]  # (B, num_classes)

        output: dict[str, jax.Array] = {"logits": logits}
        if self.config.moe_num_experts > 1:
            moe_aux_state = nnx.state(self, MoEAuxLoss)
            aux_leaves = jax.tree.leaves(moe_aux_state)
            output["moe_aux_loss"] = sum(aux_leaves) if aux_leaves else jnp.zeros(())
        return output
