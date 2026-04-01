from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig, dtype_from_name

from .blocks import BlockFactory
from .common import (
    LearnedPositionEmbedding,
    RMSNorm,
    TokenEmbedding,
    build_attention_bias_base,
    build_rope_cache,
    dropout,
)
from .moe import MoEAuxLoss


class OLMoJax(nnx.Module):
    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs, remat_mode: str = "none"):
        self.config = config
        self.remat_mode = remat_mode
        self.wte = TokenEmbedding(config.vocab_size, config.d_model, rngs=rngs)
        self.ln_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.blocks = nnx.List(
            [BlockFactory.build(config, rngs=rngs, block_type=block_type) for block_type in config.resolved_block_types()]
        )
        self.wpe = None if (config.rope or config.alibi) else LearnedPositionEmbedding(
            config.max_sequence_length, config.d_model, rngs=rngs
        )
        self.ff_out = None if config.tie_embeddings else TokenEmbedding(config.vocab_size, config.d_model, rngs=rngs)

    def __call__(
        self,
        input_ids: jax.Array,
        *,
        attention_mask: Optional[jax.Array] = None,
        attention_bias: Optional[jax.Array] = None,
        document_ids: Optional[jax.Array] = None,
        deterministic: bool = True,
        dropout_key: Optional[jax.Array] = None,
        return_hidden_states: bool = False,
    ) -> dict[str, jax.Array]:
        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_sequence_length:
            raise ValueError("Input sequence is longer than max_sequence_length")
        x = self.wte(input_ids)
        if self.wpe is not None:
            positions = jnp.arange(seq_len)[None, :]
            x = x + self.wpe(positions)
        x = dropout(x, self.config.embedding_dropout, deterministic, dropout_key)
        x = x.astype(dtype_from_name(self.config.compute_dtype))
        rope_cache = None
        if self.config.rope:
            rope_cache = build_rope_cache(seq_len, self.config.d_model // self.config.n_heads, dtype=x.dtype)
        attention_bias_base = build_attention_bias_base(
            seq_len,
            n_heads=self.config.n_heads,
            sliding_window=self.config.sliding_window,
            use_alibi=self.config.alibi,
            dtype=x.dtype,
        )
        hidden_states = []
        block_keys = (
            jax.random.split(dropout_key, self.config.n_layers)
            if dropout_key is not None
            else [None] * self.config.n_layers
        )
        for block, block_key in zip(self.blocks, block_keys):
            if self.remat_mode == "full":
                def block_fn(x, attention_mask, attention_bias, document_ids):
                    return block(
                        x,
                        rope_cache=rope_cache,
                        attention_bias_base=attention_bias_base,
                        attention_mask=attention_mask,
                        attention_bias=attention_bias,
                        document_ids=document_ids,
                        deterministic=deterministic,
                        dropout_key=block_key,
                    )

                x = jax.checkpoint(block_fn)(x, attention_mask, attention_bias, document_ids)
            else:
                x = block(
                    x,
                    rope_cache=rope_cache,
                    attention_bias_base=attention_bias_base,
                    attention_mask=attention_mask,
                    attention_bias=attention_bias,
                    document_ids=document_ids,
                    deterministic=deterministic,
                    dropout_key=block_key,
                )
            if return_hidden_states:
                hidden_states.append(x)
        x = self.ln_f(x)
        x = x.astype(jnp.float32)
        logits = (
            self.wte.attend(x)
            if self.config.tie_embeddings
            else self.ff_out.attend(x)
        )
        output = {"logits": logits}
        if return_hidden_states:
            output["hidden_states"] = hidden_states
        # Collect MoE auxiliary losses from all layers
        if self.config.moe_num_experts > 1:
            moe_aux_state = nnx.state(self, MoEAuxLoss)
            aux_leaves = jax.tree.leaves(moe_aux_state)
            output["moe_aux_loss"] = sum(aux_leaves) if aux_leaves else jnp.zeros(())
        return output
