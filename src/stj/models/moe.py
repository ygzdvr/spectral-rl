from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from stj.config import ModelConfig

from .common import FeedForward


class MoEAuxLoss(nnx.Variable):
    """Variable tag for MoE auxiliary losses, so they can be collected separately."""
    pass


class Router(nnx.Module):
    """Top-k token router for Mixture of Experts."""

    def __init__(self, d_model: int, num_experts: int, *, rngs: nnx.Rngs):
        key = rngs.params()
        limit = 1.0 / (d_model**0.5)
        self.gate = nnx.Param(
            jax.random.uniform(key, (d_model, num_experts), minval=-limit, maxval=limit)
        )

    def __call__(self, x: jax.Array, top_k: int) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Route tokens to experts.

        Returns:
            weights: (batch, seq_len, top_k) softmax weights for selected experts
            indices: (batch, seq_len, top_k) selected expert indices
            router_logits: (batch, seq_len, num_experts) raw logits for aux loss
        """
        logits = jnp.einsum("...d,de->...e", x, self.gate)
        top_k_logits, top_k_indices = jax.lax.top_k(logits, top_k)
        weights = jax.nn.softmax(top_k_logits.astype(jnp.float32), axis=-1)
        return weights.astype(x.dtype), top_k_indices, logits


def load_balancing_loss(
    router_logits: jax.Array,
    top_k_indices: jax.Array,
    num_experts: int,
) -> jax.Array:
    """Switch Transformer load-balancing auxiliary loss.

    Encourages uniform expert utilization by penalizing the dot product
    of per-expert fraction of tokens routed and per-expert mean routing probability.
    """
    logits_flat = router_logits.reshape(-1, num_experts)
    indices_flat = top_k_indices.reshape(-1, top_k_indices.shape[-1])
    num_tokens = logits_flat.shape[0]

    expert_mask = jax.nn.one_hot(indices_flat, num_experts).sum(axis=1)
    f = expert_mask.sum(axis=0) / num_tokens

    probs = jax.nn.softmax(logits_flat.astype(jnp.float32), axis=-1)
    p = probs.mean(axis=0)

    return (f * p * num_experts).sum()


class MoELayer(nnx.Module):
    """Mixture of Experts layer that replaces a single FeedForward.

    Stores the auxiliary load-balancing loss in self.aux_loss (an MoEAuxLoss variable)
    after each forward pass so it can be collected by the model.
    """

    def __init__(self, config: ModelConfig, *, rngs: nnx.Rngs):
        hidden = int(config.d_model * config.mlp_ratio)
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.router = Router(config.d_model, self.num_experts, rngs=rngs)
        self.experts = nnx.List([
            FeedForward(
                config.d_model,
                hidden,
                activation=config.activation,
                use_bias=config.use_bias,
                rngs=rngs,
            )
            for _ in range(self.num_experts)
        ])
        self.aux_loss = MoEAuxLoss(jnp.zeros((), dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        """Forward pass through MoE.

        Returns:
            output: (batch, seq_len, d_model) weighted combination of expert outputs
        """
        batch, seq_len, d_model = x.shape
        weights, indices, router_logits = self.router(x, self.top_k)

        # Compute all expert outputs and stack: (num_experts, batch, seq_len, d_model)
        expert_outputs = jnp.stack([expert(x) for expert in self.experts], axis=0)

        # Gather selected expert outputs for each token
        batch_idx = jnp.arange(batch)[:, None, None]
        seq_idx = jnp.arange(seq_len)[None, :, None]
        selected = expert_outputs[indices, batch_idx, seq_idx, :]  # (B, S, K, D)

        # Weighted sum over top-k experts
        output = jnp.einsum("bskd,bsk->bsd", selected, weights)

        # Store aux loss for collection
        self.aux_loss = MoEAuxLoss(
            load_balancing_loss(router_logits, indices, self.num_experts)
        )

        return output


def make_ff_or_moe(config: ModelConfig, *, rngs: nnx.Rngs) -> nnx.Module:
    """Factory: returns MoELayer if moe_num_experts > 1, else a plain FeedForward."""
    if config.moe_num_experts > 1:
        return MoELayer(config, rngs=rngs)
    hidden = int(config.d_model * config.mlp_ratio)
    return FeedForward(
        config.d_model,
        hidden,
        activation=config.activation,
        use_bias=config.use_bias,
        rngs=rngs,
    )
