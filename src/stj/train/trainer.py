from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Any, Iterator

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.experimental import multihost_utils
from rich.console import Console

from stj.checkpoint import OrbaxManager
from stj.config import TrainConfig
from stj.data import DeterministicShardedBatchIterator, MemMapSequenceDataset
from stj.export import export_hf_bundle
from stj.models import OLMoJax

from .losses import cross_entropy_loss
from .optim import build_optimizer, current_learning_rate, global_norm_from_pure_tree
from .partitioning import Partitioner, initialize_distributed
from .state import TrainLoopState


console = Console()


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        initialize_distributed(cfg.partition)
        self.process_count = jax.process_count()
        self.process_index = jax.process_index()
        self.partitioner = Partitioner(cfg.partition)
        self.wandb_run = None
        local_batch_size = cfg.data.global_batch_size // self.process_count
        if local_batch_size % cfg.data.microbatch_size != 0:
            raise ValueError("Per-process batch size must be divisible by microbatch_size")
        if cfg.data.microbatch_size % self.partitioner.data_parallel_size != 0:
            raise ValueError(
                "microbatch_size must be divisible by the data-parallel shard count "
                f"({self.partitioner.data_parallel_size})"
            )
        self.local_batch_size = local_batch_size
        self.microbatch_size = cfg.data.microbatch_size
        self.model = OLMoJax(cfg.model, rngs=nnx.Rngs(cfg.seed), remat_mode=cfg.remat)
        self.optimizer, self.schedule = build_optimizer(self.model, cfg)
        self.graphdef, nnx_state = nnx.split((self.model, self.optimizer))
        self.loop_state = TrainLoopState.create(nnx_state=nnx_state, seed=cfg.seed)
        self.checkpoints = OrbaxManager(cfg.checkpoint.save_dir, keep_last=cfg.checkpoint.keep_last)
        Path(cfg.checkpoint.save_dir).mkdir(parents=True, exist_ok=True)
        cfg.save(Path(cfg.checkpoint.save_dir) / "config.yaml")
        self.train_index_log = Path(cfg.checkpoint.save_dir) / "train_indices_rank0.txt"
        self._compiled_train_step = self._build_train_step()
        self._compiled_eval_step = self._build_eval_step()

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

    def _init_wandb(self) -> None:
        if not self.cfg.wandb.enabled or self.process_index != 0:
            return

        try:
            wandb = importlib.import_module("wandb")
        except ImportError as exc:
            raise RuntimeError("wandb logging is enabled but the 'wandb' package is not installed") from exc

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

    def _synthetic_batches(self) -> Iterator[tuple[int, dict[str, np.ndarray], np.ndarray]]:
        rng = np.random.default_rng(self.cfg.seed + self.process_index)
        for step in range(int(self.loop_state.step), self.cfg.max_steps):
            input_ids = rng.integers(
                low=0,
                high=self.cfg.model.vocab_size,
                size=(self.local_batch_size, self.cfg.model.max_sequence_length),
                dtype=np.int32,
            )
            labels = np.roll(input_ids, -1, axis=1)
            labels[:, -1] = self.cfg.data.ignore_index
            yield step, {"input_ids": input_ids, "labels": labels}, np.arange(self.local_batch_size, dtype=np.int64)

    def _synthetic_eval_batches(self) -> Iterator[tuple[int, dict[str, np.ndarray], np.ndarray]]:
        rng = np.random.default_rng(self.cfg.seed + 10_000 + self.process_index)
        max_batches = self.cfg.eval.max_batches if self.cfg.eval.max_batches >= 0 else 1
        for step in range(max_batches):
            input_ids = rng.integers(
                low=0,
                high=self.cfg.model.vocab_size,
                size=(self.local_batch_size, self.cfg.model.max_sequence_length),
                dtype=np.int32,
            )
            labels = np.roll(input_ids, -1, axis=1)
            labels[:, -1] = self.cfg.data.ignore_index
            yield step, {"input_ids": input_ids, "labels": labels}, np.arange(self.local_batch_size, dtype=np.int64)

    def _data_iterator(self, train: bool = True):
        paths = self.cfg.data.train_paths if train else self.cfg.data.eval_paths
        index_path = self.cfg.data.train_index_path if train else self.cfg.data.eval_index_path
        if not paths:
            return self._synthetic_batches() if train else self._synthetic_eval_batches()
        dataset = MemMapSequenceDataset(
            paths=paths,
            sequence_length=self.cfg.model.max_sequence_length,
            dtype=self.cfg.data.memmap_dtype,
            ignore_index=self.cfg.data.ignore_index,
            loss_mask_paths=(self.cfg.data.train_loss_mask_paths if train else self.cfg.data.eval_loss_mask_paths) or None,
        )
        iterator = DeterministicShardedBatchIterator(
            dataset,
            global_batch_size=self.cfg.data.global_batch_size,
            process_count=self.process_count,
            process_index=self.process_index,
            shuffle=self.cfg.data.shuffle if train else False,
            seed=self.cfg.data.seed,
            start_step=int(self.loop_state.step) if train else 0,
            index_path=index_path,
        )
        if train:
            max_steps = self.cfg.max_steps - int(self.loop_state.step)
        elif self.cfg.eval.max_batches < 0:
            max_steps = max(1, math.ceil(len(dataset) / self.cfg.data.global_batch_size))
        else:
            max_steps = self.cfg.eval.max_batches
        return iterator.iter_batches(max_steps=max_steps)

    def _build_train_step(self):
        ignore_index = self.cfg.data.ignore_index
        z_loss_multiplier = self.cfg.z_loss_multiplier
        moe_aux_loss_coeff = self.cfg.model.moe_aux_loss_coeff
        schedule = self.schedule
        num_microbatches = self.local_batch_size // self.microbatch_size

        @jax.jit
        def train_step(graphdef, loop_state: TrainLoopState, batch: dict[str, jax.Array]):
            model, optimizer = nnx.merge(graphdef, loop_state.nnx_state)
            batch_size = batch["input_ids"].shape[0]
            next_key, dropout_key = jax.random.split(loop_state.rng_key)

            # Split model into pure state for use inside scan
            model_graphdef, model_state = nnx.split(model)

            # Reshape batch into microbatches: (B, S) -> (num_micro, micro_bs, S)
            def _reshape(x):
                return x.reshape(num_microbatches, -1, *x.shape[1:])

            micro_batches = jax.tree.map(_reshape, batch)

            def pure_loss_fn(params, micro_batch, micro_key):
                model_i = nnx.merge(model_graphdef, params)
                labels = micro_batch["labels"]
                if "loss_mask" in micro_batch:
                    labels = jnp.where(micro_batch["loss_mask"], labels, ignore_index)
                output = model_i(
                    micro_batch["input_ids"],
                    document_ids=micro_batch.get("document_ids"),
                    deterministic=False,
                    dropout_key=micro_key,
                )
                return cross_entropy_loss(
                    output["logits"],
                    labels,
                    ignore_index=ignore_index,
                    z_loss_multiplier=z_loss_multiplier,
                    moe_aux_loss=output.get("moe_aux_loss"),
                    moe_aux_loss_coeff=moe_aux_loss_coeff,
                )

            grad_fn = jax.value_and_grad(pure_loss_fn, has_aux=True)

            # Accumulate gradients over microbatches using scan
            dropout_keys = jax.random.split(dropout_key, num_microbatches)

            def accum_step(carry, xs):
                acc_grads, acc_loss, acc_ce, acc_z, acc_moe, acc_tokens = carry
                micro_batch, micro_key = xs

                (loss_i, aux_i), grads_i = grad_fn(model_state, micro_batch, micro_key)
                acc_grads = jax.tree.map(jnp.add, acc_grads, grads_i)
                return (
                    acc_grads,
                    acc_loss + loss_i,
                    acc_ce + aux_i["ce_loss"],
                    acc_z + aux_i["z_loss"],
                    acc_moe + aux_i["moe_aux_loss"],
                    acc_tokens + aux_i["tokens"],
                ), None

            # Initialize accumulators with zeros shaped like model params
            init_grads = jax.tree.map(jnp.zeros_like, model_state)
            init_carry = (
                init_grads,
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.int32),
            )

            (acc_grads, total_loss, total_ce, total_z, total_moe, total_tokens), _ = jax.lax.scan(
                accum_step,
                init_carry,
                (micro_batches, dropout_keys),
            )

            # Average gradients and losses over microbatches
            avg_grads = jax.tree.map(lambda g: g / num_microbatches, acc_grads)
            avg_loss = total_loss / num_microbatches
            avg_ce = total_ce / num_microbatches
            avg_z = total_z / num_microbatches
            avg_moe = total_moe / num_microbatches

            optimizer.update(model, avg_grads)
            next_nnx_state = nnx.state((model, optimizer))
            next_loop_state = loop_state.replace(
                nnx_state=next_nnx_state,
                rng_key=next_key,
                step=loop_state.step + 1,
                tokens_seen=loop_state.tokens_seen + total_tokens,
                examples_seen=loop_state.examples_seen + batch_size,
            )
            metrics = {
                "loss": avg_loss,
                "ce_loss": avg_ce,
                "z_loss": avg_z,
                "moe_aux_loss": avg_moe,
                "grad_norm": global_norm_from_pure_tree(avg_grads),
                "lr": current_learning_rate(schedule, loop_state.step),
                "tokens_seen": next_loop_state.tokens_seen,
            }
            return next_loop_state, metrics

        return train_step

    def _build_eval_step(self):
        ignore_index = self.cfg.data.ignore_index
        z_loss_multiplier = self.cfg.z_loss_multiplier
        moe_aux_loss_coeff = self.cfg.model.moe_aux_loss_coeff
        num_microbatches = self.local_batch_size // self.microbatch_size

        @jax.jit
        def eval_step(graphdef, nnx_state, batch: dict[str, jax.Array]):
            model, optimizer = nnx.merge(graphdef, nnx_state)
            del optimizer

            def _reshape(x):
                return x.reshape(num_microbatches, -1, *x.shape[1:])

            micro_batches = jax.tree.map(_reshape, batch)

            def eval_micro(carry, micro_batch):
                acc_loss, acc_ce, acc_z, acc_moe, acc_tokens = carry
                labels = micro_batch["labels"]
                if "loss_mask" in micro_batch:
                    labels = jnp.where(micro_batch["loss_mask"], labels, ignore_index)
                output = model(
                    micro_batch["input_ids"],
                    document_ids=micro_batch.get("document_ids"),
                    deterministic=True,
                )
                loss, aux = cross_entropy_loss(
                    output["logits"],
                    labels,
                    ignore_index=ignore_index,
                    z_loss_multiplier=z_loss_multiplier,
                    moe_aux_loss=output.get("moe_aux_loss"),
                    moe_aux_loss_coeff=moe_aux_loss_coeff,
                )
                return (
                    acc_loss + loss,
                    acc_ce + aux["ce_loss"],
                    acc_z + aux["z_loss"],
                    acc_moe + aux["moe_aux_loss"],
                    acc_tokens + aux["tokens"],
                ), None

            init_carry = (
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros((), dtype=jnp.int32),
            )

            (total_loss, total_ce, total_z, total_moe, total_tokens), _ = jax.lax.scan(
                eval_micro,
                init_carry,
                micro_batches,
            )
            return {
                "loss": total_loss / num_microbatches,
                "ce_loss": total_ce / num_microbatches,
                "z_loss": total_z / num_microbatches,
                "moe_aux_loss": total_moe / num_microbatches,
                "tokens": total_tokens,
            }

        return eval_step

    def _write_indices(self, step: int, indices: np.ndarray) -> None:
        if not self.cfg.data.save_data_indices or self.process_index != 0:
            return
        self.train_index_log.parent.mkdir(parents=True, exist_ok=True)
        with self.train_index_log.open("a") as f:
            serialized = ",".join(str(int(i)) for i in indices.tolist())
            f.write(f"{step}\t{serialized}\n")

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

    def train(self, max_steps: int | None = None) -> None:
        target_steps = max_steps or self.cfg.max_steps
        iterator = self._data_iterator(train=True)
        try:
            for step, batch_np, indices in iterator:
                if step >= target_steps:
                    break
                self._write_indices(step, indices)
                batch = self.partitioner.globalize_batch(batch_np)
                self.loop_state, metrics = self._compiled_train_step(self.graphdef, self.loop_state, batch)
                metrics_host = {
                    key: float(value)
                    for key, value in jax.device_get(metrics).items()
                }
                if self.process_index == 0:
                    self._log_wandb({f"train/{key}": value for key, value in metrics_host.items()}, step=step)
                if step % self.cfg.log_every == 0 and self.process_index == 0:
                    console.log(
                        f"step={step:05d} "
                        f"loss={metrics_host['loss']:.4f} "
                        f"lr={metrics_host['lr']:.6f} "
                        f"grad_norm={metrics_host['grad_norm']:.4f}"
                    )
                if (step + 1) % self.cfg.checkpoint.save_every == 0:
                    self.save_checkpoint()
                if (step + 1) % self.cfg.eval.eval_every == 0:
                    self.evaluate()
            self.save_checkpoint()
        finally:
            self._finish_wandb()

    def evaluate(self) -> dict[str, float]:
        iterator = self._data_iterator(train=False)
        total_tokens = 0.0
        weighted_sums = {
            "loss": 0.0,
            "ce_loss": 0.0,
            "z_loss": 0.0,
            "moe_aux_loss": 0.0,
        }
        for _, batch_np, _ in iterator:
            batch = self.partitioner.globalize_batch(batch_np)
            metrics = self._compiled_eval_step(self.graphdef, self.loop_state.nnx_state, batch)
            metrics_host = {
                key: float(value)
                for key, value in jax.device_get(metrics).items()
            }
            batch_tokens = metrics_host["tokens"]
            total_tokens += batch_tokens
            for key in weighted_sums:
                weighted_sums[key] += metrics_host[key] * batch_tokens
        global_totals = self._sum_across_processes(
            {
                "tokens": total_tokens,
                **weighted_sums,
            }
        )
        total_tokens = global_totals["tokens"]
        eval_metrics = {
            key: (global_totals[key] / total_tokens if total_tokens > 0 else float("nan"))
            for key in weighted_sums
        }
        eval_metrics["tokens"] = total_tokens
        eval_metrics["perplexity"] = float(np.exp(eval_metrics["ce_loss"])) if total_tokens > 0 else float("nan")
        if self.process_index == 0:
            self._log_wandb({f"eval/{key}": value for key, value in eval_metrics.items()}, step=int(self.loop_state.step))
            console.log(
                " ".join(
                    [
                        f"eval_loss={eval_metrics['loss']:.4f}",
                        f"eval_ce_loss={eval_metrics['ce_loss']:.4f}",
                        f"eval_z_loss={eval_metrics['z_loss']:.4f}",
                        f"eval_moe_aux_loss={eval_metrics['moe_aux_loss']:.4f}",
                        f"eval_ppl={eval_metrics['perplexity']:.4f}",
                        f"eval_tokens={int(total_tokens)}",
                    ]
                )
            )
        return eval_metrics

    def save_checkpoint(self):
        # Sync trained parameters from loop_state back to model/optimizer objects.
        # Training updates loop_state.nnx_state inside JIT but not self.model.
        nnx.update((self.model, self.optimizer), self.loop_state.nnx_state)
        self.checkpoints.save(
            step=int(self.loop_state.step),
            model=self.model,
            optimizer=self.optimizer,
            loop_state=self.loop_state,
            config_dict=self.cfg.asdict(),
        )
        self.graphdef, self.loop_state = self._refresh_graph_state()

    def export(self, output_dir: str | Path) -> Path:
        return export_hf_bundle(self.model, output_dir, self.cfg.asdict())
