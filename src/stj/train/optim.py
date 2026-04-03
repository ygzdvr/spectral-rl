from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from stj.config import OptimizerType, SchedulerType, TrainConfig


class AdaptiveClipState(NamedTuple):
    ema_norm: jax.Array


def adaptive_clip_by_global_norm(ratio: float, beta: float = 0.95, eps: float = 1e-6) -> optax.GradientTransformation:
    def init_fn(params):
        del params
        return AdaptiveClipState(ema_norm=jnp.array(0.0, dtype=jnp.float32))

    def update_fn(updates, state, params=None):
        del params
        grad_norm = optax.global_norm(updates)
        ema_norm = jnp.where(
            state.ema_norm > 0.0,
            beta * state.ema_norm + (1.0 - beta) * grad_norm,
            grad_norm,
        )
        threshold = jnp.maximum(ema_norm * ratio, eps)
        scale = jnp.minimum(1.0, threshold / (grad_norm + eps))
        updates = jax.tree_util.tree_map(lambda g: g * scale, updates)
        return updates, AdaptiveClipState(ema_norm=ema_norm)

    return optax.GradientTransformation(init_fn, update_fn)


def _build_mask(tree: Any, path: tuple[str, ...], cfg) -> Any:
    if isinstance(tree, nnx.Variable):
        leaf_name = path[-1] if path else ""
        path_text = "/".join(str(part) for part in path)
        if leaf_name in {"A_log", "D", "dt_bias"}:
            return False
        if not cfg.decay_norm_and_bias and leaf_name in {"bias", "scale"}:
            return False
        if not cfg.decay_embeddings and "embedding" in path_text:
            return False
        # ViT-5: no weight decay on register tokens, CLS token, LayerScale gamma
        if "register_tokens" in path_text or "cls_token" in path_text:
            return False
        if leaf_name == "gamma" and "layer_scale" in path_text:
            return False
        return True
    if isinstance(tree, nnx.State):
        return nnx.map_state(lambda child_path, value: _build_mask(value, child_path, cfg), tree)
    if isinstance(tree, Mapping):
        return {key: _build_mask(value, path + (str(key),), cfg) for key, value in tree.items()}
    leaf_name = path[-1] if path else ""
    path_text = "/".join(str(part) for part in path)
    if leaf_name in {"A_log", "D", "dt_bias"}:
        return False
    if not cfg.decay_norm_and_bias and leaf_name in {"bias", "scale"}:
        return False
    if not cfg.decay_embeddings and "embedding" in path_text:
        return False
    if "register_tokens" in path_text or "cls_token" in path_text:
        return False
    if leaf_name == "gamma" and "layer_scale" in path_text:
        return False
    return True


def build_schedule(cfg: TrainConfig):
    base_lr = cfg.optimizer.learning_rate
    warmup_steps = max(cfg.scheduler.warmup_steps, 1)
    total_steps = max(cfg.max_steps, warmup_steps + 1)
    min_lr = base_lr * cfg.scheduler.min_lr_ratio

    if cfg.scheduler.scheduler_type == SchedulerType.constant:
        return optax.constant_schedule(base_lr)
    if cfg.scheduler.scheduler_type == SchedulerType.linear:
        warmup = optax.linear_schedule(0.0, base_lr, warmup_steps)
        decay = optax.linear_schedule(base_lr, min_lr, max(total_steps - warmup_steps, 1))
        return optax.join_schedules([warmup, decay], [warmup_steps])
    if cfg.scheduler.scheduler_type == SchedulerType.inverse_sqrt:
        def schedule(step):
            step = jnp.maximum(step, 1)
            warm = jnp.minimum(1.0, step / warmup_steps)
            scale = jnp.sqrt(warmup_steps / step)
            return base_lr * warm * scale

        return schedule
    if cfg.scheduler.scheduler_type == SchedulerType.cosine_linear_envelope:
        cosine = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=base_lr,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=min_lr,
        )

        def schedule(step):
            envelope = jnp.maximum(1.0 - step / max(total_steps, 1), cfg.scheduler.min_lr_ratio)
            return cosine(step) * envelope

        return schedule
    if cfg.scheduler.scheduler_type == SchedulerType.max:
        def schedule(step):
            linear = 1.0 - step / max(total_steps, 1)
            cosine = 0.5 * (1.0 + jnp.cos(jnp.pi * step / max(total_steps, 1)))
            return base_lr * jnp.maximum(linear, cosine * cfg.scheduler.min_lr_ratio)

        return schedule
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=base_lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=min_lr,
    )


def current_learning_rate(schedule, step: int | jax.Array) -> jax.Array:
    return jnp.asarray(schedule(step), dtype=jnp.float32)


def global_norm_from_pure_tree(tree: Any) -> jax.Array:
    return optax.global_norm(tree)


def build_optimizer(model, cfg: TrainConfig) -> tuple[nnx.Optimizer, Any]:
    schedule = build_schedule(cfg)
    param_tree = nnx.state(model, nnx.Param)
    decay_mask = _build_mask(param_tree, (), cfg.optimizer)

    clip_transforms = []
    if cfg.optimizer.max_grad_norm is not None:
        clip_transforms.append(optax.clip_by_global_norm(cfg.optimizer.max_grad_norm))
    if cfg.optimizer.max_grad_norm_ratio is not None:
        clip_transforms.append(
            adaptive_clip_by_global_norm(cfg.optimizer.max_grad_norm_ratio, cfg.optimizer.grad_norm_ema_beta)
        )

    if cfg.optimizer.optimizer_type == OptimizerType.adamw:
        base_tx = optax.adamw(
            learning_rate=schedule,
            b1=cfg.optimizer.beta1,
            b2=cfg.optimizer.beta2,
            eps=cfg.optimizer.eps,
            weight_decay=cfg.optimizer.weight_decay,
            mask=decay_mask,
        )
    else:
        base_tx = optax.chain(
            optax.scale_by_lion(b1=cfg.optimizer.beta1, b2=cfg.optimizer.beta2),
            optax.add_decayed_weights(cfg.optimizer.weight_decay, mask=decay_mask),
            optax.scale_by_schedule(schedule),
            optax.scale(-1.0),
        )

    tx = optax.chain(*clip_transforms, base_tx) if clip_transforms else base_tx
    return nnx.Optimizer(model, tx, wrt=nnx.Param), schedule
