from __future__ import annotations

import jax
import jax.numpy as jnp


def cross_entropy_loss(
    logits: jax.Array,
    labels: jax.Array,
    *,
    ignore_index: int = -100,
    z_loss_multiplier: float = 0.0,
    moe_aux_loss: jax.Array | None = None,
    moe_aux_loss_coeff: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    labels = labels.astype(jnp.int32)
    valid = labels != ignore_index
    safe_labels = jnp.where(valid, labels, 0)
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    gathered = jnp.take_along_axis(log_probs, safe_labels[..., None], axis=-1)[..., 0]
    token_loss = -gathered * valid
    token_count = jnp.maximum(valid.sum(), 1)
    ce_loss = token_loss.sum() / token_count
    z_loss = jnp.array(0.0, dtype=jnp.float32)
    if z_loss_multiplier > 0.0:
        z_term = jnp.square(jax.nn.logsumexp(logits.astype(jnp.float32), axis=-1)) * valid
        z_loss = z_loss_multiplier * (z_term.sum() / token_count)
    moe_loss = jnp.array(0.0, dtype=jnp.float32)
    if moe_aux_loss is not None and moe_aux_loss_coeff > 0.0:
        moe_loss = moe_aux_loss_coeff * moe_aux_loss
    total = ce_loss + z_loss + moe_loss
    return total, {"ce_loss": ce_loss, "z_loss": z_loss, "moe_aux_loss": moe_loss, "tokens": token_count}

