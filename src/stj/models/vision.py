from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig, PoolingType, dtype_from_name

from .blocks import BlockFactory
from .common import Dense, RMSNorm, build_bidirectional_attention_bias, build_rope_2d_cache, dropout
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


class VisionTransformer(nnx.Module):
    """ViT-style encoder with optional ViT-5 features (LayerScale, QK-Norm, 2D RoPE, registers)."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        num_classes: int,
        image_size: int,
        patch_size: int,
        pooling_type: PoolingType = PoolingType.cls,
        rngs: nnx.Rngs,
        remat_mode: str = "none",
    ):
        self.config = config
        self.remat_mode = remat_mode
        self.pooling_type = pooling_type
        self.num_classes = num_classes

        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels=3, d_model=config.d_model, rngs=rngs)
        num_patches = self.patch_embed.num_patches

        # CLS token
        self.use_cls = pooling_type == PoolingType.cls
        if self.use_cls:
            cls_key = rngs.params()
            self.cls_token = nnx.Param(
                jax.random.truncated_normal(cls_key, -2.0, 2.0, (1, 1, config.d_model)) * 0.02
            )
        else:
            self.cls_token = None

        # Register tokens (ViT-5)
        self.num_register_tokens = config.num_register_tokens
        if config.num_register_tokens > 0:
            reg_key = rngs.params()
            self.register_tokens = nnx.Param(
                jax.random.truncated_normal(
                    reg_key, -2.0, 2.0, (1, config.num_register_tokens, config.d_model)
                ) * 0.02
            )
        else:
            self.register_tokens = None

        # Positional embeddings
        self.rope_2d = config.rope_2d
        pos_key = rngs.params()
        head_dim = config.d_model // config.n_heads

        if config.rope_2d:
            # APE on patches only (ViT-5 style: patches get APE, CLS/registers do not)
            self.pos_embed = nnx.Param(
                jax.random.truncated_normal(pos_key, -2.0, 2.0, (1, num_patches, config.d_model)) * 0.02
            )
            # Build 2D RoPE caches once
            grid_size = image_size // patch_size
            patch_cos, patch_sin = build_rope_2d_cache(grid_size, grid_size, head_dim, theta=config.rope_theta)
            self._patch_rope_cos = patch_cos  # (num_patches, head_dim)
            self._patch_rope_sin = patch_sin
            if config.num_register_tokens > 0:
                reg_grid = int(math.ceil(math.sqrt(config.num_register_tokens)))
                reg_cos, reg_sin = build_rope_2d_cache(reg_grid, reg_grid, head_dim, theta=config.register_rope_theta)
                self._reg_rope_cos = reg_cos  # (reg_grid^2, head_dim)
                self._reg_rope_sin = reg_sin
            else:
                self._reg_rope_cos = None
                self._reg_rope_sin = None
        else:
            # Legacy: APE over full seq (CLS + patches)
            seq_len = num_patches + (1 if self.use_cls else 0)
            self.pos_embed = nnx.Param(jax.random.normal(pos_key, (1, seq_len, config.d_model)) * 0.02)
            self._patch_rope_cos = None
            self._patch_rope_sin = None
            self._reg_rope_cos = None
            self._reg_rope_sin = None

        # Transformer blocks
        self.blocks = nnx.List(
            [BlockFactory.build(config, rngs=rngs, block_type=bt) for bt in config.resolved_block_types()]
        )
        self.ln_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        # Classification head
        limit = 1.0 / math.sqrt(config.d_model)
        head_key = rngs.params()
        self.head_weight = nnx.Param(
            jax.random.uniform(head_key, (config.d_model, num_classes), minval=-limit, maxval=limit)
        )
        self.head_bias = nnx.Param(jnp.zeros((num_classes,)))

    def _build_full_rope_cache(self) -> tuple[jax.Array, jax.Array]:
        """Assemble RoPE cache: [CLS=identity | patches=2D | registers=reg_2D]."""
        head_dim = self.config.d_model // self.config.n_heads
        parts_cos, parts_sin = [], []

        # CLS: identity RoPE (cos=1, sin=0 => no rotation)
        if self.use_cls:
            parts_cos.append(jnp.ones((1, head_dim)))
            parts_sin.append(jnp.zeros((1, head_dim)))

        # Patches: factorized 2D RoPE
        parts_cos.append(self._patch_rope_cos)
        parts_sin.append(self._patch_rope_sin)

        # Registers: separate high-frequency RoPE
        if self._reg_rope_cos is not None:
            parts_cos.append(self._reg_rope_cos[:self.num_register_tokens])
            parts_sin.append(self._reg_rope_sin[:self.num_register_tokens])

        cos = jnp.concatenate(parts_cos, axis=0)  # (total_seq, head_dim)
        sin = jnp.concatenate(parts_sin, axis=0)
        return cos, sin

    def __call__(
        self,
        images: jax.Array,
        *,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> dict[str, jax.Array]:
        x = self.patch_embed(images)  # (B, N_patches, D)

        # Add APE to patches (before prepending CLS) when using 2D RoPE
        if self.rope_2d:
            x = x + self.pos_embed[...]

        # Prepend CLS token
        if self.use_cls:
            B = x.shape[0]
            cls_tokens = jnp.broadcast_to(self.cls_token[...], (B, 1, self.config.d_model))
            x = jnp.concatenate([cls_tokens, x], axis=1)  # (B, 1+N, D)

        # Legacy APE (over full CLS+patches seq)
        if not self.rope_2d:
            x = x + self.pos_embed[...][:, : x.shape[1], :]

        # Append register tokens
        if self.register_tokens is not None:
            B = x.shape[0]
            regs = jnp.broadcast_to(
                self.register_tokens[...], (B, self.num_register_tokens, self.config.d_model)
            )
            x = jnp.concatenate([x, regs], axis=1)  # (B, 1+N+R, D)

        x = dropout(x, self.config.embedding_dropout, deterministic, dropout_key)
        x = x.astype(dtype_from_name(self.config.compute_dtype))

        # Build RoPE cache
        rope_cache = None
        if self.rope_2d:
            rope_cache = self._build_full_rope_cache()

        # Non-causal attention bias
        attention_bias_base = build_bidirectional_attention_bias(x.shape[1], dtype=x.dtype)

        block_keys = (
            jax.random.split(dropout_key, self.config.n_layers)
            if dropout_key is not None
            else [None] * self.config.n_layers
        )
        for block, block_key in zip(self.blocks, block_keys):
            if self.remat_mode == "full":
                def block_fn(x):
                    return block(
                        x,
                        rope_cache=rope_cache,
                        attention_bias_base=attention_bias_base,
                        deterministic=deterministic,
                        dropout_key=block_key,
                    )
                x = jax.checkpoint(block_fn)(x)
            else:
                x = block(
                    x,
                    rope_cache=rope_cache,
                    attention_bias_base=attention_bias_base,
                    deterministic=deterministic,
                    dropout_key=block_key,
                )

        x = self.ln_f(x)
        x = x.astype(jnp.float32)

        # Pool (exclude register tokens from mean pooling)
        if self.pooling_type == PoolingType.cls:
            x = x[:, 0]  # (B, D)
        else:
            end = x.shape[1] - self.num_register_tokens if self.num_register_tokens > 0 else x.shape[1]
            x = x[:, :end].mean(axis=1)  # (B, D)

        # Classification head
        logits = x @ self.head_weight[...] + self.head_bias[...]  # (B, num_classes)

        output: dict[str, jax.Array] = {"logits": logits}
        if self.config.moe_num_experts > 1:
            moe_aux_state = nnx.state(self, MoEAuxLoss)
            aux_leaves = jax.tree.leaves(moe_aux_state)
            output["moe_aux_loss"] = sum(aux_leaves) if aux_leaves else jnp.zeros(())
        return output
