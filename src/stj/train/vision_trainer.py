"""Vision classification trainer mirroring the LM Trainer."""
from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.experimental import multihost_utils
from rich.console import Console

from stj.checkpoint import OrbaxManager
from stj.config import VisionTrainConfig
from stj.data import DeterministicShardedBatchIterator
from stj.data.vision import ImageClassificationDataset, make_synthetic_dataset, mixup_cutmix
from stj.models.vision import VisionTransformer

from .optim import build_optimizer, current_learning_rate, global_norm_from_pure_tree
from .partitioning import Partitioner, initialize_distributed
from .state import TrainLoopState

console = Console()


def classification_loss(
    logits: jax.Array,
    labels: jax.Array,
    *,
    num_classes: int,
    label_smoothing: float = 0.0,
    moe_aux_loss: jax.Array | None = None,
    moe_aux_loss_coeff: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    batch_size = logits.shape[0]

    # Support soft labels from mixup/cutmix (ndim==2)
    if labels.ndim == 2:
        soft_targets = labels
        hard_labels = soft_targets.argmax(axis=-1)
        log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        ce_loss = -(soft_targets * log_probs).sum(axis=-1).mean()
    else:
        hard_labels = labels.astype(jnp.int32)
        if label_smoothing > 0.0:
            one_hot = jax.nn.one_hot(hard_labels, num_classes)
            smooth = one_hot * (1.0 - label_smoothing) + label_smoothing / num_classes
            log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
            ce_loss = -(smooth * log_probs).sum(axis=-1).mean()
        else:
            ce_loss = optax.softmax_cross_entropy_with_integer_labels(
                logits.astype(jnp.float32), hard_labels
            ).mean()

    top1_correct = (logits.argmax(axis=-1) == hard_labels).sum()
    top5_indices = jax.lax.top_k(logits, min(5, num_classes))[1]
    top5_correct = jnp.any(top5_indices == hard_labels[:, None], axis=-1).sum()

    moe_loss = jnp.zeros((), dtype=jnp.float32)
    if moe_aux_loss is not None and moe_aux_loss_coeff > 0.0:
        moe_loss = moe_aux_loss_coeff * moe_aux_loss

    total = ce_loss + moe_loss
    return total, {
        "ce_loss": ce_loss,
        "moe_aux_loss": moe_loss,
        "top1_correct": top1_correct,
        "top5_correct": top5_correct,
        "count": jnp.array(batch_size, dtype=jnp.int32),
    }


def bce_classification_loss(
    logits: jax.Array,
    labels: jax.Array,
    *,
    num_classes: int,
    moe_aux_loss: jax.Array | None = None,
    moe_aux_loss_coeff: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """BCE loss for ViT-5 pretraining."""
    batch_size = logits.shape[0]

    if labels.ndim == 2:
        targets = labels
        hard_labels = targets.argmax(axis=-1)
    else:
        hard_labels = labels.astype(jnp.int32)
        targets = jax.nn.one_hot(hard_labels, num_classes)

    ce_loss = optax.sigmoid_binary_cross_entropy(
        logits.astype(jnp.float32), targets
    ).mean()

    top1_correct = (logits.argmax(axis=-1) == hard_labels).sum()
    top5_indices = jax.lax.top_k(logits, min(5, num_classes))[1]
    top5_correct = jnp.any(top5_indices == hard_labels[:, None], axis=-1).sum()

    moe_loss = jnp.zeros((), dtype=jnp.float32)
    if moe_aux_loss is not None and moe_aux_loss_coeff > 0.0:
        moe_loss = moe_aux_loss_coeff * moe_aux_loss

    total = ce_loss + moe_loss
    return total, {
        "ce_loss": ce_loss,
        "moe_aux_loss": moe_loss,
        "top1_correct": top1_correct,
        "top5_correct": top5_correct,
        "count": jnp.array(batch_size, dtype=jnp.int32),
    }


def _build_vision_schedule(cfg: VisionTrainConfig, total_steps: int, steps_per_epoch: int):
    """Build lr schedule. total_steps = max_epochs * steps_per_epoch."""
    base_lr = cfg.optimizer.learning_rate
    # warmup_steps < 0 means |warmup_steps| epochs
    if cfg.scheduler.warmup_steps < 0:
        warmup_steps = abs(cfg.scheduler.warmup_steps) * steps_per_epoch
    else:
        warmup_steps = max(cfg.scheduler.warmup_steps, 1)
    min_lr = base_lr * cfg.scheduler.min_lr_ratio
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=base_lr,
        warmup_steps=warmup_steps,
        decay_steps=max(total_steps, warmup_steps + 1),
        end_value=min_lr,
    )


def _build_vision_optimizer(model, cfg: VisionTrainConfig, schedule):
    """Build optimizer with the vision-specific schedule."""
    from .optim import _build_mask

    param_tree = nnx.state(model, nnx.Param)
    decay_mask = _build_mask(param_tree, (), cfg.optimizer)

    clip_transforms = []
    if cfg.optimizer.max_grad_norm is not None:
        clip_transforms.append(optax.clip_by_global_norm(cfg.optimizer.max_grad_norm))

    opt_type = str(cfg.optimizer.optimizer_type)
    if opt_type == "lamb":
        base_tx = optax.lamb(
            learning_rate=schedule,
            b1=cfg.optimizer.beta1,
            b2=cfg.optimizer.beta2,
            eps=cfg.optimizer.eps,
            weight_decay=cfg.optimizer.weight_decay,
            mask=decay_mask,
        )
    else:
        base_tx = optax.adamw(
            learning_rate=schedule,
            b1=cfg.optimizer.beta1,
            b2=cfg.optimizer.beta2,
            eps=cfg.optimizer.eps,
            weight_decay=cfg.optimizer.weight_decay,
            mask=decay_mask,
        )
    tx = optax.chain(*clip_transforms, base_tx) if clip_transforms else base_tx
    return nnx.Optimizer(model, tx, wrt=nnx.Param), schedule


class VisionTrainer:
    def __init__(self, cfg: VisionTrainConfig):
        self.cfg = cfg
        initialize_distributed(cfg.partition)
        self.process_count = jax.process_count()
        self.process_index = jax.process_index()
        self.partitioner = Partitioner(cfg.partition)
        self.wandb_run = None

        local_batch_size = cfg.data.global_batch_size // self.process_count
        if local_batch_size % cfg.data.microbatch_size != 0:
            raise ValueError("Per-process batch size must be divisible by microbatch_size")
        self.local_batch_size = local_batch_size
        self.microbatch_size = cfg.data.microbatch_size

        # Datasets
        self.train_dataset = self._make_dataset(train=True)
        self.val_dataset = self._make_dataset(train=False)

        # Repeated augmentation: multiply effective dataset size
        effective_train_size = len(self.train_dataset) * max(cfg.data.repeated_aug, 1)
        steps_per_epoch = math.ceil(effective_train_size / cfg.data.global_batch_size)
        self.steps_per_epoch = steps_per_epoch
        total_steps = cfg.max_epochs * steps_per_epoch

        # Model
        num_patches = (cfg.data.image_size // cfg.data.patch_size) ** 2
        seq_len = num_patches + (1 if cfg.pooling_type == "cls" else 0) + cfg.model.num_register_tokens
        assert cfg.model.max_sequence_length >= seq_len, (
            f"model.max_sequence_length ({cfg.model.max_sequence_length}) must be >= "
            f"total sequence length ({seq_len})"
        )

        self.model = VisionTransformer(
            cfg.model,
            num_classes=cfg.data.num_classes,
            image_size=cfg.data.image_size,
            patch_size=cfg.data.patch_size,
            pooling_type=cfg.pooling_type,
            rngs=nnx.Rngs(cfg.seed),
            remat_mode=cfg.remat,
        )

        # Optimizer with vision-specific schedule
        schedule = _build_vision_schedule(cfg, total_steps, steps_per_epoch)
        self.optimizer, self.schedule = _build_vision_optimizer(self.model, cfg, schedule)

        # EMA
        if cfg.ema_decay > 0.0:
            self.ema_params = jax.tree.map(jnp.copy, nnx.state(self.model, nnx.Param))
        else:
            self.ema_params = None

        self.graphdef, nnx_state = nnx.split((self.model, self.optimizer))
        self.loop_state = TrainLoopState.create(nnx_state=nnx_state, seed=cfg.seed)
        self.checkpoints = OrbaxManager(cfg.checkpoint.save_dir, keep_last=cfg.checkpoint.keep_last)
        Path(cfg.checkpoint.save_dir).mkdir(parents=True, exist_ok=True)
        cfg.save(Path(cfg.checkpoint.save_dir) / "config.yaml")

        self._compiled_train_step = self._build_train_step()
        self._compiled_eval_step = self._build_eval_step()

        # Mixup/cutmix config
        self._use_mixup = cfg.data.mixup_alpha > 0 or cfg.data.cutmix_alpha > 0

        resume_path = cfg.checkpoint.resume_from or self.checkpoints.latest_checkpoint()
        if resume_path:
            self.loop_state = self.checkpoints.restore(
                path=resume_path,
                model=self.model,
                optimizer=self.optimizer,
                loop_state=self.loop_state,
            )
            self.graphdef, self.loop_state = self._refresh_graph_state()

        self._init_wandb()

    def _make_dataset(self, train: bool) -> ImageClassificationDataset:
        cfg = self.cfg
        if train:
            img_path = cfg.data.train_image_path
            lbl_path = cfg.data.train_label_path
        else:
            img_path = cfg.data.val_image_path
            lbl_path = cfg.data.val_label_path

        if not img_path or not lbl_path:
            n = 1024 if train else 256
            return make_synthetic_dataset(
                n, cfg.data.image_size, cfg.data.num_classes,
                seed=cfg.seed + (0 if train else 10000),
                train=train,
                three_augment=cfg.data.three_augment if train else False,
                color_jitter=cfg.data.color_jitter if train else 0.0,
                random_erasing=cfg.data.random_erasing if train else 0.0,
            )

        return ImageClassificationDataset(
            image_path=img_path,
            label_path=lbl_path,
            image_size=cfg.data.image_size,
            cache_size=cfg.data.cache_size,
            train=train,
            seed=cfg.data.seed,
            three_augment_enabled=cfg.data.three_augment if train else False,
            color_jitter_strength=cfg.data.color_jitter if train else 0.0,
            random_erasing_prob=cfg.data.random_erasing if train else 0.0,
        )

    def _init_wandb(self) -> None:
        if not self.cfg.wandb.enabled or self.process_index != 0:
            return
        try:
            wandb = importlib.import_module("wandb")
        except ImportError as exc:
            raise RuntimeError("wandb is enabled but not installed") from exc
        init_kwargs = {
            "project": self.cfg.wandb.project,
            "name": self.cfg.run_name,
            "config": self.cfg.asdict(),
            "mode": self.cfg.wandb.mode,
            "tags": self.cfg.wandb.tags,
            "resume": "allow",
            "id": self.cfg.run_name,
        }
        if self.cfg.wandb.entity:
            init_kwargs["entity"] = self.cfg.wandb.entity
        if self.cfg.wandb.dir:
            init_kwargs["dir"] = self.cfg.wandb.dir
        self.wandb_run = wandb.init(**init_kwargs)

    def _log_wandb(self, metrics: dict[str, float], step: int) -> None:
        if self.wandb_run is None:
            return
        self.wandb_run.log(metrics, step=step)

    def _finish_wandb(self) -> None:
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _refresh_graph_state(self):
        _, nnx_state = nnx.split((self.model, self.optimizer))
        return self.graphdef, self.loop_state.replace(nnx_state=nnx_state)

    def _data_iterator(self, dataset: ImageClassificationDataset, start_step: int = 0):
        return DeterministicShardedBatchIterator(
            dataset,
            global_batch_size=self.cfg.data.global_batch_size,
            process_count=self.process_count,
            process_index=self.process_index,
            shuffle=self.cfg.data.shuffle if dataset.train else False,
            seed=self.cfg.data.seed,
            start_step=start_step,
        )

    def _build_train_step(self):
        num_classes = self.cfg.data.num_classes
        label_smoothing = self.cfg.label_smoothing
        moe_aux_loss_coeff = self.cfg.model.moe_aux_loss_coeff
        loss_type = str(self.cfg.loss_type)
        schedule = self.schedule
        num_microbatches = self.local_batch_size // self.microbatch_size

        @jax.jit
        def train_step(graphdef, loop_state: TrainLoopState, batch: dict[str, jax.Array]):
            model, optimizer = nnx.merge(graphdef, loop_state.nnx_state)
            batch_size = batch["images"].shape[0]
            next_key, dropout_key = jax.random.split(loop_state.rng_key)

            model_graphdef, model_state = nnx.split(model)

            def _reshape(x):
                return x.reshape(num_microbatches, -1, *x.shape[1:])

            micro_batches = jax.tree.map(_reshape, batch)

            def pure_loss_fn(params, micro_batch, micro_key):
                model_i = nnx.merge(model_graphdef, params)
                output = model_i(
                    micro_batch["images"],
                    deterministic=False,
                    dropout_key=micro_key,
                )
                if loss_type == "bce":
                    return bce_classification_loss(
                        output["logits"],
                        micro_batch["labels"],
                        num_classes=num_classes,
                        moe_aux_loss=output.get("moe_aux_loss"),
                        moe_aux_loss_coeff=moe_aux_loss_coeff,
                    )
                return classification_loss(
                    output["logits"],
                    micro_batch["labels"],
                    num_classes=num_classes,
                    label_smoothing=label_smoothing,
                    moe_aux_loss=output.get("moe_aux_loss"),
                    moe_aux_loss_coeff=moe_aux_loss_coeff,
                )

            grad_fn = jax.value_and_grad(pure_loss_fn, has_aux=True)
            dropout_keys = jax.random.split(dropout_key, num_microbatches)

            def accum_step(carry, xs):
                acc_grads, acc_loss, acc_ce, acc_moe, acc_top1, acc_top5, acc_count = carry
                micro_batch, micro_key = xs
                (loss_i, aux_i), grads_i = grad_fn(model_state, micro_batch, micro_key)
                acc_grads = jax.tree.map(jnp.add, acc_grads, grads_i)
                return (
                    acc_grads,
                    acc_loss + loss_i,
                    acc_ce + aux_i["ce_loss"],
                    acc_moe + aux_i["moe_aux_loss"],
                    acc_top1 + aux_i["top1_correct"],
                    acc_top5 + aux_i["top5_correct"],
                    acc_count + aux_i["count"],
                ), None

            init_grads = jax.tree.map(jnp.zeros_like, model_state)
            init_carry = (
                init_grads,
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.int32),
                jnp.zeros((), dtype=jnp.int32),
                jnp.zeros((), dtype=jnp.int32),
            )

            (acc_grads, total_loss, total_ce, total_moe, total_top1, total_top5, total_count), _ = jax.lax.scan(
                accum_step, init_carry, (micro_batches, dropout_keys),
            )

            avg_grads = jax.tree.map(lambda g: g / num_microbatches, acc_grads)
            avg_loss = total_loss / num_microbatches
            avg_ce = total_ce / num_microbatches
            avg_moe = total_moe / num_microbatches
            top1_acc = total_top1.astype(jnp.float32) / total_count.astype(jnp.float32)
            top5_acc = total_top5.astype(jnp.float32) / total_count.astype(jnp.float32)

            optimizer.update(model, avg_grads)
            next_nnx_state = nnx.state((model, optimizer))
            next_loop_state = loop_state.replace(
                nnx_state=next_nnx_state,
                rng_key=next_key,
                step=loop_state.step + 1,
                tokens_seen=loop_state.tokens_seen + total_count,
                examples_seen=loop_state.examples_seen + batch_size,
            )
            metrics = {
                "loss": avg_loss,
                "ce_loss": avg_ce,
                "moe_aux_loss": avg_moe,
                "top1_acc": top1_acc,
                "top5_acc": top5_acc,
                "grad_norm": global_norm_from_pure_tree(avg_grads),
                "lr": current_learning_rate(schedule, loop_state.step),
            }
            return next_loop_state, metrics

        return train_step

    def _build_eval_step(self):
        num_classes = self.cfg.data.num_classes
        num_microbatches = self.local_batch_size // self.microbatch_size

        @jax.jit
        def eval_step(graphdef, nnx_state, batch: dict[str, jax.Array]):
            model, optimizer = nnx.merge(graphdef, nnx_state)
            del optimizer

            def _reshape(x):
                return x.reshape(num_microbatches, -1, *x.shape[1:])

            micro_batches = jax.tree.map(_reshape, batch)

            def eval_micro(carry, micro_batch):
                acc_loss, acc_top1, acc_top5, acc_count = carry
                output = model(micro_batch["images"], deterministic=True)
                loss, aux = classification_loss(
                    output["logits"],
                    micro_batch["labels"],
                    num_classes=num_classes,
                    label_smoothing=0.0,
                )
                return (
                    acc_loss + loss,
                    acc_top1 + aux["top1_correct"],
                    acc_top5 + aux["top5_correct"],
                    acc_count + aux["count"],
                ), None

            init_carry = (
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.int32),
                jnp.zeros((), dtype=jnp.int32),
                jnp.zeros((), dtype=jnp.int32),
            )
            (total_loss, total_top1, total_top5, total_count), _ = jax.lax.scan(
                eval_micro, init_carry, micro_batches,
            )
            return {
                "loss": total_loss / num_microbatches,
                "top1_correct": total_top1,
                "top5_correct": total_top5,
                "count": total_count,
            }

        return eval_step

    def _update_ema(self):
        """Update EMA params from current model params."""
        if self.ema_params is None:
            return
        model, _ = nnx.merge(self.graphdef, self.loop_state.nnx_state)
        current_params = nnx.state(model, nnx.Param)
        decay = self.cfg.ema_decay
        self.ema_params = jax.tree.map(
            lambda e, p: decay * e + (1.0 - decay) * p,
            self.ema_params, current_params,
        )

    def _sum_across_processes(self, metrics: dict[str, float]) -> dict[str, float]:
        if self.process_count == 1:
            return metrics
        gathered = multihost_utils.process_allgather(
            {key: np.asarray(value, dtype=np.float64) for key, value in metrics.items()}
        )
        return {
            key: float(np.asarray(values, dtype=np.float64).sum())
            for key, values in gathered.items()
        }

    def train(self) -> None:
        cfg = self.cfg
        try:
            for epoch in range(cfg.max_epochs):
                start_step = epoch * self.steps_per_epoch
                iterator = self._data_iterator(self.train_dataset, start_step=start_step)
                steps_this_epoch = self.steps_per_epoch

                for step, batch_np, indices in iterator.iter_batches(max_steps=steps_this_epoch):
                    global_step = step

                    # Apply mixup/cutmix on CPU before transfer
                    if self._use_mixup:
                        mix_rng = np.random.default_rng(int(global_step) + cfg.seed)
                        batch_np["images"], batch_np["labels"] = mixup_cutmix(
                            mix_rng, batch_np["images"], batch_np["labels"],
                            cfg.data.mixup_alpha, cfg.data.cutmix_alpha,
                            cfg.data.mixup_switch_prob, cfg.data.num_classes,
                        )

                    batch = self.partitioner.globalize_batch(batch_np)
                    self.loop_state, metrics = self._compiled_train_step(
                        self.graphdef, self.loop_state, batch
                    )

                    # EMA update
                    self._update_ema()

                    metrics_host = {k: float(v) for k, v in jax.device_get(metrics).items()}

                    if self.process_index == 0:
                        self._log_wandb(
                            {f"train/{k}": v for k, v in metrics_host.items()},
                            step=global_step,
                        )
                    if global_step % cfg.log_every == 0 and self.process_index == 0:
                        console.log(
                            f"epoch={epoch:03d} step={global_step:05d} "
                            f"loss={metrics_host['loss']:.4f} "
                            f"top1={metrics_host['top1_acc']:.4f} "
                            f"lr={metrics_host['lr']:.6f}"
                        )

                # End of epoch
                if (epoch + 1) % cfg.checkpoint.save_every == 0:
                    self.save_checkpoint()
                if (epoch + 1) % cfg.eval.eval_every == 0:
                    self.evaluate(epoch=epoch)

            self.save_checkpoint()
        finally:
            self._finish_wandb()

    def evaluate(self, epoch: int = 0) -> dict[str, float]:
        val_steps = math.ceil(len(self.val_dataset) / self.cfg.data.global_batch_size)
        iterator = self._data_iterator(self.val_dataset, start_step=0)

        total_correct_1 = 0.0
        total_correct_5 = 0.0
        total_count = 0.0
        total_loss = 0.0

        for _, batch_np, _ in iterator.iter_batches(max_steps=val_steps):
            batch = self.partitioner.globalize_batch(batch_np)
            metrics = self._compiled_eval_step(
                self.graphdef, self.loop_state.nnx_state, batch
            )
            metrics_host = {k: float(v) for k, v in jax.device_get(metrics).items()}
            total_correct_1 += metrics_host["top1_correct"]
            total_correct_5 += metrics_host["top5_correct"]
            total_count += metrics_host["count"]
            total_loss += metrics_host["loss"] * metrics_host["count"]

        global_totals = self._sum_across_processes({
            "top1_correct": total_correct_1,
            "top5_correct": total_correct_5,
            "count": total_count,
            "loss": total_loss,
        })
        count = max(global_totals["count"], 1.0)
        eval_metrics = {
            "loss": global_totals["loss"] / count,
            "top1_acc": global_totals["top1_correct"] / count,
            "top5_acc": global_totals["top5_correct"] / count,
            "count": count,
        }
        if self.process_index == 0:
            self._log_wandb(
                {f"eval/{k}": v for k, v in eval_metrics.items()},
                step=int(self.loop_state.step),
            )
            console.log(
                f"[eval] epoch={epoch:03d} "
                f"loss={eval_metrics['loss']:.4f} "
                f"top1={eval_metrics['top1_acc']:.4f} "
                f"top5={eval_metrics['top5_acc']:.4f}"
            )
        return eval_metrics

    def save_checkpoint(self):
        self.checkpoints.save(
            step=int(self.loop_state.step),
            model=self.model,
            optimizer=self.optimizer,
            loop_state=self.loop_state,
            config_dict=self.cfg.asdict(),
        )
        self.graphdef, self.loop_state = self._refresh_graph_state()
