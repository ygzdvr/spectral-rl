from __future__ import annotations

import math
from typing import Optional

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import BlockType, ModelConfig

from .attention import MultiHeadAttention
from .common import Dense, FeedForward, LayerScale, RMSNorm, drop_path, dropout
from .mamba import Mamba2Mixer, MambaMixer
from .moe import make_ff_or_moe
from .stu import STUMixer


def _make_mamba_mixer(config: ModelConfig, *, rngs: nnx.Rngs, branch_dim: int | None = None) -> nnx.Module:
    if config.mamba_version == 2:
        return Mamba2Mixer(config, rngs=rngs, branch_dim=branch_dim)
    return MambaMixer(config, rngs=rngs, branch_dim=branch_dim)


class ResidualBlock(nnx.Module):
    def __init__(self, config: ModelConfig, *, mixer: nnx.Module, rngs: nnx.Rngs):
        self.config = config
        self.mixer = mixer
        self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ff = make_ff_or_moe(config, rngs=rngs)
        self.layer_scale_1 = LayerScale(config.d_model, config.layer_scale_init) if config.layer_scale else None
        self.layer_scale_2 = LayerScale(config.d_model, config.layer_scale_init) if config.layer_scale else None
        self.drop_path_rate = config.drop_path_rate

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
        k1, k2, k_attn = (jax.random.split(dropout_key, 3) if dropout_key is not None else (None, None, None))
        h = self.norm1(x)
        if isinstance(self.mixer, MultiHeadAttention):
            h = self.mixer(
                h,
                rope_cache=rope_cache,
                attention_bias_base=attention_bias_base,
                attention_mask=attention_mask,
                attention_bias=attention_bias,
                document_ids=document_ids,
                deterministic=deterministic,
                dropout_key=k_attn,
            )
        else:
            h = self.mixer(h)
        if self.layer_scale_1 is not None:
            h = self.layer_scale_1(h)
        if self.drop_path_rate > 0.0:
            x = x + drop_path(h, self.drop_path_rate, deterministic, k1)
        else:
            x = x + dropout(h, self.config.residual_dropout, deterministic, k1)
        h2 = self.ff(self.norm2(x))
        if self.layer_scale_2 is not None:
            h2 = self.layer_scale_2(h2)
        if self.drop_path_rate > 0.0:
            return x + drop_path(h2, self.drop_path_rate, deterministic, k2)
        else:
            return x + dropout(h2, self.config.residual_dropout, deterministic, k2)


class STUSandwichBlock(nnx.Module):
    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs):
        hidden = int(config.d_model * config.mlp_ratio)
        self.config = config
        self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm3 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ff_in = FeedForward(
            config.d_model,
            hidden,
            activation=config.activation,
            use_bias=config.use_bias,
            rngs=rngs,
        )
        self.stu = STUMixer(config, rngs=rngs)
        self.ff_out = FeedForward(
            config.d_model,
            hidden,
            activation=config.activation,
            use_bias=config.use_bias,
            rngs=rngs,
        )
        self.layer_scale_1 = LayerScale(config.d_model, config.layer_scale_init) if config.layer_scale else None
        self.layer_scale_2 = LayerScale(config.d_model, config.layer_scale_init) if config.layer_scale else None
        self.layer_scale_3 = LayerScale(config.d_model, config.layer_scale_init) if config.layer_scale else None
        self.drop_path_rate = config.drop_path_rate

    def __call__(
        self,
        x: jax.Array,
        *,
        rope_cache=None,
        attention_bias_base=None,
        attention_mask=None,
        attention_bias=None,
        document_ids=None,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        del rope_cache, attention_bias_base, attention_mask, attention_bias, document_ids
        k1, k2, k3 = (jax.random.split(dropout_key, 3) if dropout_key is not None else (None, None, None))

        def _residual(h, key):
            if self.drop_path_rate > 0.0:
                return drop_path(h, self.drop_path_rate, deterministic, key)
            return dropout(h, self.config.residual_dropout, deterministic, key)

        h1 = self.ff_in(self.norm1(x))
        if self.layer_scale_1 is not None:
            h1 = self.layer_scale_1(h1)
        x = x + _residual(h1, k1)
        h2 = self.stu(self.norm2(x))
        if self.layer_scale_2 is not None:
            h2 = self.layer_scale_2(h2)
        x = x + _residual(h2, k2)
        h3 = self.ff_out(self.norm3(x))
        if self.layer_scale_3 is not None:
            h3 = self.layer_scale_3(h3)
        return x + _residual(h3, k3)


class MixedBlock(nnx.Module):
    def __init__(self, config: ModelConfig, *, include_attn: bool, include_stu: bool, include_mamba: bool, rngs):
        self.config = config
        self.include_attn = include_attn
        self.include_stu = include_stu
        self.include_mamba = include_mamba
        self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        self.use_multi_head = (config.attn_heads + config.stu_heads + config.mamba_heads) > 0

        if self.use_multi_head:
            head_dim = config.d_model // config.n_heads
            # Validate: active heads must sum to n_heads
            active_heads = 0
            if include_attn:
                active_heads += config.attn_heads
            if include_stu:
                active_heads += config.stu_heads
            if include_mamba:
                active_heads += config.mamba_heads
            if active_heads != config.n_heads:
                raise ValueError(
                    f"Active head counts must sum to n_heads={config.n_heads}, "
                    f"got {active_heads} (attn={config.attn_heads if include_attn else 0}, "
                    f"stu={config.stu_heads if include_stu else 0}, "
                    f"mamba={config.mamba_heads if include_mamba else 0})"
                )
            attn_dim = config.attn_heads * head_dim if include_attn else 0
            stu_dim = config.stu_heads * head_dim if include_stu else 0
            mamba_dim = config.mamba_heads * head_dim if include_mamba else 0
            self.attn = MultiHeadAttention(config, rngs=rngs, branch_dim=attn_dim) if include_attn else None
            self.stu = STUMixer(config, rngs=rngs, branch_dim=stu_dim) if include_stu else None
            self.mamba = _make_mamba_mixer(config, rngs=rngs, branch_dim=mamba_dim) if include_mamba else None
        else:
            self.attn = MultiHeadAttention(config, rngs=rngs) if include_attn else None
            self.stu = STUMixer(config, rngs=rngs) if include_stu else None
            self.mamba = _make_mamba_mixer(config, rngs=rngs) if include_mamba else None

        # Per-branch gating: learned W_gate per branch with SiLU
        # Gate input is d_model, gate output matches each branch's output dim
        self.n_branches = int(include_attn) + int(include_stu) + int(include_mamba)
        if config.head_gating and self.n_branches > 0:
            if self.use_multi_head:
                # Each branch has its own output dim; build per-branch gates
                branch_dims = []
                if include_attn:
                    branch_dims.append(attn_dim)
                if include_stu:
                    branch_dims.append(stu_dim)
                if include_mamba:
                    branch_dims.append(mamba_dim)
                self.branch_gates = nnx.List([
                    Dense(config.d_model, bd, use_bias=False, rngs=rngs) for bd in branch_dims
                ])
            else:
                self.branch_gates = nnx.List([
                    Dense(config.d_model, config.d_model, use_bias=False, rngs=rngs)
                    for _ in range(self.n_branches)
                ])
        else:
            self.branch_gates = None

        self.ff = make_ff_or_moe(config, rngs=rngs)
        self.layer_scale_1 = LayerScale(config.d_model, config.layer_scale_init) if config.layer_scale else None
        self.layer_scale_2 = LayerScale(config.d_model, config.layer_scale_init) if config.layer_scale else None
        self.drop_path_rate = config.drop_path_rate

    def __call__(
        self,
        x: jax.Array,
        *,
        rope_cache=None,
        attention_bias_base=None,
        attention_mask=None,
        attention_bias=None,
        document_ids=None,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
    ) -> jax.Array:
        k1, k2, k_attn, k_branch = (jax.random.split(dropout_key, 4) if dropout_key is not None else (None, None, None, None))
        h = self.norm1(x)
        branches = []
        if self.attn is not None:
            branches.append(
                self.attn(
                    h,
                    rope_cache=rope_cache,
                    attention_bias_base=attention_bias_base,
                    attention_mask=attention_mask,
                    attention_bias=attention_bias,
                    document_ids=document_ids,
                    deterministic=deterministic,
                    dropout_key=k_attn,
                )
            )
        if self.stu is not None:
            branches.append(self.stu(h))
        if self.mamba is not None:
            branches.append(self.mamba(h))
        # Branch-level head dropout: drop entire branch outputs
        if self.config.head_dropout > 0.0 and not deterministic and k_branch is not None:
            bsz = x.shape[0]
            n_branches = len(branches)
            keep_prob = 1.0 - self.config.head_dropout
            branch_mask = jax.random.bernoulli(k_branch, keep_prob, shape=(n_branches, bsz, 1, 1))
            branches = [b * (m / keep_prob) for b, m in zip(branches, branch_mask)]
        # Branch-level gating: per-branch learned gating with SiLU
        if self.branch_gates is not None:
            for i in range(len(branches)):
                gate = jax.nn.silu(self.branch_gates[i](h))
                branches[i] = branches[i] * gate
        if self.use_multi_head:
            mixed = jnp.concatenate(branches, axis=-1)
        else:
            weights = []
            if self.attn is not None:
                weights.append(self.config.attn_ratio)
            if self.stu is not None:
                weights.append(self.config.stu_ratio)
            if self.mamba is not None:
                weights.append(self.config.mamba_ratio)
            total_weight = sum(weights)
            mixed = sum(branch * (weight / total_weight) for branch, weight in zip(branches, weights))
        if self.layer_scale_1 is not None:
            mixed = self.layer_scale_1(mixed)
        if self.drop_path_rate > 0.0:
            x = x + drop_path(mixed, self.drop_path_rate, deterministic, k1)
        else:
            x = x + dropout(mixed, self.config.residual_dropout, deterministic, k1)
        h2 = self.ff(self.norm2(x))
        if self.layer_scale_2 is not None:
            h2 = self.layer_scale_2(h2)
        if self.drop_path_rate > 0.0:
            return x + drop_path(h2, self.drop_path_rate, deterministic, k2)
        else:
            return x + dropout(h2, self.config.residual_dropout, deterministic, k2)


class BlockFactory:
    @staticmethod
    def build(config: ModelConfig, *, rngs: nnx.Rngs, block_type: Optional[BlockType] = None) -> nnx.Module:
        block_type = block_type or config.block_type
        if block_type == BlockType.attn:
            return ResidualBlock(config, mixer=MultiHeadAttention(config, rngs=rngs), rngs=rngs)
        if block_type == BlockType.stu:
            return ResidualBlock(config, mixer=STUMixer(config, rngs=rngs), rngs=rngs)
        if block_type == BlockType.mamba:
            return ResidualBlock(config, mixer=_make_mamba_mixer(config, rngs=rngs), rngs=rngs)
        if block_type == BlockType.stu_sandwich:
            return STUSandwichBlock(config, rngs=rngs)
        if block_type == BlockType.attn_stu:
            return MixedBlock(config, include_attn=True, include_stu=True, include_mamba=False, rngs=rngs)
        if block_type == BlockType.attn_mamba:
            return MixedBlock(config, include_attn=True, include_stu=False, include_mamba=True, rngs=rngs)
        if block_type == BlockType.stu_mamba:
            return MixedBlock(config, include_attn=False, include_stu=True, include_mamba=True, rngs=rngs)
        if block_type == BlockType.attn_stu_mamba:
            return MixedBlock(config, include_attn=True, include_stu=True, include_mamba=True, rngs=rngs)
        raise ValueError(f"Unsupported block type {block_type!r}")
