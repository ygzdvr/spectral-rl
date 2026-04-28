"""PPO training loop in flax.nnx.

Pattern: single jit-compiled ``actor_step`` per rollout that
    (1) collects ``rollout_len * num_envs`` transitions with the current policy,
    (2) computes GAE advantages and optionally normalizes them,
    (3) performs ``k_epochs * num_minibatches`` PPO updates via nested ``lax.scan``.

We use ``optax`` directly (not ``nnx.Optimizer``) because chaining many updates
through a functional ``lax.scan`` carry is cleaner than mutating ``nnx.Optimizer``
state in place.

See PLAN.md §5.2.
"""
from __future__ import annotations

import importlib
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Optional

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from stj.checkpoint import OrbaxManager

from .config import RLTrainConfig
from .env_bridge import create_env, wrap_for_training
from .history import history_seed, init_history
from .losses import (
    explained_variance,
    gaussian_entropy,
    gaussian_log_prob,
    ppo_policy_loss,
    ppo_value_loss,
    tanh_gaussian_log_prob,
)
from .normalizer import RunningStats, init_stats, update_stats
from .policy import ActorCritic
from .rollout import (
    RolloutCarry,
    collect_rollout,
    flatten_time_and_env,
    shuffle_and_split,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loop state
# ---------------------------------------------------------------------------


@flax.struct.dataclass
class RLLoopState:
    """Jit-friendly mutable state threaded through actor steps."""

    ac_params: Any             # nnx.State of the ActorCritic module
    opt_state: Any             # optax OptState pytree
    rng_key: jax.Array
    actor_step: jax.Array      # int32
    env_steps: jax.Array       # int32 (< 2.1B suffices for single-run budgets)
    gradient_updates: jax.Array  # int32

    @classmethod
    def create(cls, *, ac_params, opt_state, seed: int) -> "RLLoopState":
        return cls(
            ac_params=ac_params,
            opt_state=opt_state,
            rng_key=jax.random.PRNGKey(seed),
            actor_step=jnp.array(0, dtype=jnp.int32),
            env_steps=jnp.array(0, dtype=jnp.int32),
            gradient_updates=jnp.array(0, dtype=jnp.int32),
        )


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


def _build_tx(
    cfg: RLTrainConfig, total_updates: int
) -> tuple[optax.GradientTransformation, optax.Schedule]:
    """Build optax transform: grad clip + AdamW + linear LR decay.

    Returns ``(tx, schedule)`` — tx is the composed transformation, schedule is
    exposed separately for LR logging.
    """
    peak_lr = cfg.optimizer.learning_rate
    end_lr = peak_lr * cfg.scheduler.min_lr_ratio
    schedule = optax.linear_schedule(
        init_value=peak_lr,
        end_value=end_lr,
        transition_steps=max(total_updates, 1),
    )
    return optax.chain(
        optax.clip_by_global_norm(cfg.ppo.max_grad_norm),
        optax.adamw(
            learning_rate=schedule,
            b1=cfg.optimizer.beta1,
            b2=cfg.optimizer.beta2,
            eps=cfg.optimizer.eps,
            weight_decay=cfg.optimizer.weight_decay,
        ),
    ), schedule


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class PPOTrainer:
    """Orchestrates PPO training: env setup, rollouts, updates, eval, ckpt."""

    def __init__(self, cfg: RLTrainConfig):
        self.cfg = cfg
        self.process_index = jax.process_index()
        self.wandb_run = None

        # -- env --------------------------------------------------------------
        raw_env = create_env(
            cfg.data.env_name,
            backend=cfg.data.backend,
            **dict(cfg.data.env_kwargs),
        )
        self.env = wrap_for_training(
            raw_env,
            episode_length=cfg.data.episode_length,
            action_repeat=cfg.data.action_repeat,
        )
        self.obs_dim = int(self.env.observation_size)
        self.action_dim = int(self.env.action_size)

        # -- actor/critic ----------------------------------------------------
        rngs = nnx.Rngs(cfg.seed)
        self.actor_critic = ActorCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            model_cfg=cfg.model,
            history_len=cfg.data.history_len,
            state_dependent_log_std=cfg.ppo.state_dependent_log_std,
            rngs=rngs,
        )
        self.ac_graphdef, ac_params = nnx.split(self.actor_critic)

        # -- optimizer (pure optax; not nnx.Optimizer) -----------------------
        total_updates = (
            cfg.total_actor_steps
            * cfg.ppo.k_epochs
            * cfg.ppo.num_minibatches
        )
        self.tx, self.schedule = _build_tx(cfg, total_updates)
        opt_state = self.tx.init(ac_params)

        self.loop_state = RLLoopState.create(
            ac_params=ac_params, opt_state=opt_state, seed=cfg.seed
        )

        # -- running stats + history + env_state (rollout carry) -------------
        env_key = jax.random.PRNGKey(cfg.seed + 10_000)
        env_keys = jax.random.split(env_key, cfg.data.num_envs)
        env_state = self.env.reset(env_keys)
        initial_obs = env_state.obs

        self.running_stats = init_stats(self.obs_dim)
        # Seed the stats with the initial batch (helps cold-start normalization).
        self.running_stats = update_stats(self.running_stats, initial_obs)

        history = init_history(
            cfg.data.num_envs, cfg.data.history_len, self.obs_dim
        )
        # Seed history with (normalized) initial obs at position K-1.
        if cfg.data.normalize_obs:
            from .normalizer import normalize as _norm
            initial_obs_normed = _norm(
                self.running_stats, initial_obs, clip=cfg.data.obs_clip
            )
        else:
            initial_obs_normed = initial_obs
        history = history_seed(history, initial_obs_normed)

        self.carry = RolloutCarry(
            env_state=env_state, history=history, running_stats=self.running_stats
        )

        # -- checkpointer ----------------------------------------------------
        self.checkpoints = OrbaxManager(
            cfg.checkpoint.save_dir, keep_last=cfg.checkpoint.keep_last
        )
        Path(cfg.checkpoint.save_dir).mkdir(parents=True, exist_ok=True)
        cfg.save(Path(cfg.checkpoint.save_dir) / "config.yaml")
        self._best_metric_value: float = -float("inf")

        # -- compile jit'd functions ----------------------------------------
        self._actor_step_fn = self._build_actor_step_fn()
        self._eval_step_fn = self._build_eval_step_fn()

        # -- optional resume -------------------------------------------------
        resume_path = cfg.checkpoint.resume_from or self.checkpoints.latest_checkpoint()
        if resume_path:
            self._restore_checkpoint(resume_path)

        self._init_wandb()

    # -----------------------------------------------------------------------
    # Compiled step functions
    # -----------------------------------------------------------------------

    def _build_actor_step_fn(self) -> Callable:
        """Return a jit-compiled ``actor_step`` closure."""
        cfg = self.cfg
        ppo_cfg = cfg.ppo

        rollout_len = ppo_cfg.rollout_len
        num_minibatches = ppo_cfg.num_minibatches
        k_epochs = ppo_cfg.k_epochs
        clip_epsilon = ppo_cfg.clip_epsilon
        value_clip_epsilon = ppo_cfg.value_clip_epsilon
        value_coef = ppo_cfg.value_coef
        entropy_coef_start = ppo_cfg.entropy_coef
        entropy_coef_end = ppo_cfg.entropy_coef_end
        action_squash = ppo_cfg.action_squash
        normalize_advantages = ppo_cfg.normalize_advantages
        # KL early-stopping (per-epoch, PLAN.md §5.2 spec).
        # After each epoch's minibatch scan completes, compute the epoch's mean
        # approx_kl. If it exceeds ``1.5 * target_kl`` (OpenAI Spinning-Up
        # threshold), gate subsequent epochs to apply zero gradient — i.e. skip
        # them. Per-EPOCH (not per-minibatch) because at small minibatch sizes
        # the per-mb KL has high stochastic variance from data subset alone,
        # which would over-throttle stable mixers (attn, stu).
        # ``target_kl <= 0`` disables early stopping.
        target_kl = ppo_cfg.target_kl
        kl_stop_enabled = target_kl > 0.0
        kl_stop_threshold = target_kl * 1.5

        normalize_obs = cfg.data.normalize_obs
        obs_clip = cfg.data.obs_clip
        gamma = ppo_cfg.gamma
        gae_lambda = ppo_cfg.gae_lambda
        reward_scaling = float(cfg.data.reward_scaling)

        total_actor_steps = cfg.total_actor_steps
        # Env-step accounting must include ``action_repeat`` — one env.step()
        # through training.wrap with action_repeat=N advances the underlying
        # env N times. Matches cfg.env_steps_per_actor_step.
        env_steps_per_rollout = (
            cfg.data.num_envs * rollout_len * cfg.data.action_repeat
        )

        ac_graphdef = self.ac_graphdef
        env = self.env
        tx = self.tx

        def _entropy_coef_at(step: jax.Array) -> jax.Array:
            # Linear anneal from entropy_coef_start -> entropy_coef_end.
            frac = jnp.clip(
                step.astype(jnp.float32) / max(total_actor_steps, 1),
                0.0, 1.0,
            )
            return entropy_coef_start + frac * (entropy_coef_end - entropy_coef_start)

        def _loss_fn(params, mb, ent_coef):
            ac = nnx.merge(ac_graphdef, params)
            mean, log_std, value_new = ac.forward_all(
                mb.obs_history, deterministic=True
            )
            if action_squash:
                log_prob_new = tanh_gaussian_log_prob(mb.pre_tanh, mean, log_std)
            else:
                log_prob_new = gaussian_log_prob(mb.pre_tanh, mean, log_std)

            policy_loss, pol_metrics = ppo_policy_loss(
                log_prob_new, mb.log_prob_old, mb.advantages, clip_epsilon
            )
            value_loss = ppo_value_loss(
                value_new, mb.value_old, mb.returns, value_clip_epsilon
            )
            entropy = jnp.mean(gaussian_entropy(log_std))
            ev = explained_variance(value_new, mb.returns)

            total_loss = (
                policy_loss + value_coef * value_loss - ent_coef * entropy
            )
            metrics = {
                **pol_metrics,
                "value_loss": value_loss,
                "entropy": entropy,
                "explained_variance": ev,
                "total_loss": total_loss,
            }
            return total_loss, metrics

        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

        @jax.jit
        def actor_step_fn(loop_state: RLLoopState, carry: RolloutCarry, key: jax.Array):
            rollout_key, update_key, next_key = jax.random.split(key, 3)

            # -- 1) rollout ---------------------------------------------------
            actor_critic = nnx.merge(ac_graphdef, loop_state.ac_params)
            batch, new_carry = collect_rollout(
                actor_critic, env, carry, rollout_key,
                rollout_len=rollout_len,
                normalize_obs=normalize_obs,
                obs_clip=obs_clip,
                action_squash=action_squash,
                gamma=gamma,
                gae_lambda=gae_lambda,
                reward_scaling=reward_scaling,
            )

            # -- 2) flatten + normalize advantages ---------------------------
            flat = flatten_time_and_env(batch)
            if normalize_advantages:
                adv = flat.advantages
                adv = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8)
                flat = flat.replace(advantages=adv)

            # -- 3) PPO updates ----------------------------------------------
            ent_coef = _entropy_coef_at(loop_state.actor_step)

            def mb_update(state_mb, mb):
                # ``gate`` is 1.0 (apply this epoch) or 0.0 (skip — zero out
                # the gradient). Gate flips at the END of an epoch based on
                # that epoch's mean approx_kl; within an epoch all minibatches
                # share the same gate value.
                params, opt_state, gate = state_mb
                (_, metrics), grads = grad_fn(params, mb, ent_coef)
                # Mask gradients with the gate; tx.update still runs, but a
                # zero grad means: no parameter delta; AdamW first/second
                # moments simply decay (no weight movement). weight_decay=0
                # in our configs so there's no silent shrinkage either.
                grads = jax.tree.map(lambda g: g * gate, grads)
                updates, opt_state = tx.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return (params, opt_state, gate), metrics

            def epoch_body(state_ep, epoch_key):
                params, opt_state, gate = state_ep
                mbs = shuffle_and_split(flat, epoch_key, num_minibatches)
                (params, opt_state, gate), mb_metrics = jax.lax.scan(
                    mb_update, (params, opt_state, gate), mbs
                )
                # Mean metrics over this epoch's minibatches.
                epoch_metrics = jax.tree.map(jnp.mean, mb_metrics)

                # Gate next epoch: keep going only if (still gated AND mean
                # approx_kl is under threshold). Once gate flips to 0 it stays.
                if kl_stop_enabled:
                    kl_ok = epoch_metrics["approx_kl"] <= kl_stop_threshold
                    new_gate = gate * kl_ok.astype(gate.dtype)
                else:
                    new_gate = gate

                # ``update_applied`` is the gate value used DURING this epoch
                # (i.e. before the post-epoch flip). Averaged across epochs
                # later, this gives the fraction of epochs that actually moved
                # the params — a clean diagnostic.
                epoch_metrics = {**epoch_metrics, "update_applied": gate}
                return (params, opt_state, new_gate), epoch_metrics

            epoch_keys = jax.random.split(update_key, k_epochs)
            initial_gate = jnp.array(1.0, dtype=jnp.float32)
            (final_params, final_opt_state, final_gate), epoch_metrics_stack = (
                jax.lax.scan(
                    epoch_body,
                    (
                        loop_state.ac_params,
                        loop_state.opt_state,
                        initial_gate,
                    ),
                    epoch_keys,
                )
            )
            # Average metrics across epochs (and minibatches).
            train_metrics = jax.tree.map(jnp.mean, epoch_metrics_stack)

            # Rollout-level metrics.
            rollout_metrics = {
                "rollout/mean_reward": jnp.mean(batch.reward),
                "rollout/done_frac": jnp.mean(batch.done.astype(jnp.float32)),
                "rollout/truncation_frac": jnp.mean(
                    batch.truncation.astype(jnp.float32)
                ),
                "rollout/advantage_mean": jnp.mean(batch.advantages),
                "rollout/advantage_std": jnp.std(batch.advantages),
                "rollout/return_mean": jnp.mean(batch.returns),
                "rollout/value_mean": jnp.mean(batch.value_old),
            }

            # Env-specific metrics from the final rollout step. Each brax env
            # exposes a ``metrics`` dict (``dist``, ``success``, ``x_position``,
            # ``forward_reward``, etc.) whose keys are env-specific but whose
            # values are all (N,) arrays (one scalar per parallel env). We
            # average across envs and prefix with ``env/`` — reviewers can
            # trace e.g. "time near goal" from these curves.
            # Sampling policy: final-step-of-rollout (rollout_len=5 → one
            # sample per 5 env-steps; at log_every=1 this is dense enough).
            env_metrics = {
                f"env/{k}": jnp.mean(v)
                for k, v in new_carry.env_state.metrics.items()
                if hasattr(v, "shape") and v.ndim >= 1
            }

            # Only count updates that were actually applied (KL-stop aware),
            # so the LR schedule doesn't over-decay when mamba/hybrids skip
            # epochs. ``train_metrics["update_applied"]`` is the mean gate
            # value across (epochs, minibatches) — equals fraction of epochs
            # whose grads were non-zero, since gate is constant within an
            # epoch.
            n_updates_max = k_epochs * num_minibatches
            n_updates_applied = (
                train_metrics["update_applied"] * n_updates_max
            ).astype(jnp.int32)
            new_loop_state = loop_state.replace(
                ac_params=final_params,
                opt_state=final_opt_state,
                rng_key=next_key,
                actor_step=loop_state.actor_step + 1,
                env_steps=loop_state.env_steps + jnp.int32(env_steps_per_rollout),
                gradient_updates=loop_state.gradient_updates + n_updates_applied,
            )

            metrics = {
                **{f"train/{k}": v for k, v in train_metrics.items()},
                **rollout_metrics,
                **env_metrics,
                "entropy_coef": ent_coef,
                "learning_rate": self.schedule(loop_state.gradient_updates),
            }
            return new_loop_state, new_carry, metrics

        return actor_step_fn

    def _build_eval_step_fn(self) -> Callable:
        """Return a jit-compiled eval function. Runs one episode per env."""
        from .evaluator import run_evaluation

        cfg = self.cfg
        ac_graphdef = self.ac_graphdef
        env = self.env
        history_len = cfg.data.history_len
        obs_dim = self.obs_dim
        episode_length = cfg.data.episode_length
        normalize_obs = cfg.data.normalize_obs
        obs_clip = cfg.data.obs_clip
        action_squash = cfg.ppo.action_squash
        deterministic = cfg.eval.deterministic_eval
        num_eval_episodes = cfg.eval.num_eval_episodes

        @jax.jit
        def eval_step_fn(ac_params, running_stats, key):
            actor_critic = nnx.merge(ac_graphdef, ac_params)
            return run_evaluation(
                actor_critic, env,
                num_eval_episodes=num_eval_episodes,
                history_len=history_len,
                obs_dim=obs_dim,
                episode_length=episode_length,
                running_stats=running_stats,
                key=key,
                normalize_obs=normalize_obs,
                obs_clip=obs_clip,
                action_squash=action_squash,
                deterministic=deterministic,
            )

        return eval_step_fn

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def train(self) -> None:
        cfg = self.cfg
        target_actor_steps = cfg.total_actor_steps
        eval_every_actor_steps = max(
            1, cfg.eval.eval_every_env_steps // cfg.env_steps_per_actor_step
        )

        try:
            t_start = time.time()
            last_log_time = t_start
            last_log_env_steps = int(self.loop_state.env_steps)

            while int(self.loop_state.actor_step) < target_actor_steps:
                key = self.loop_state.rng_key
                self.loop_state, self.carry, metrics = self._actor_step_fn(
                    self.loop_state, self.carry, key
                )
                step = int(self.loop_state.actor_step)

                if step % cfg.log_every == 0 and self.process_index == 0:
                    now = time.time()
                    env_steps_now = int(self.loop_state.env_steps)
                    sps = (env_steps_now - last_log_env_steps) / max(
                        now - last_log_time, 1e-6
                    )
                    last_log_time = now
                    last_log_env_steps = env_steps_now
                    metrics_host = {
                        k: float(np.asarray(v)) for k, v in metrics.items()
                    }
                    metrics_host["env_steps"] = env_steps_now
                    metrics_host["sps"] = sps
                    # Append env-specific metrics as "env/k=v" pairs so the
                    # log line is env-agnostic: whatever the env exposes gets
                    # logged. plot_loss_curves.py can grep env/ lines and
                    # collate by key.
                    env_metric_parts = [
                        f"{k.replace('env/', 'env_')}={v:.4f}"
                        for k, v in sorted(metrics_host.items())
                        if k.startswith("env/")
                    ]
                    env_tail = (" " + " ".join(env_metric_parts)) if env_metric_parts else ""
                    logger.info(
                        "actor_step=%d env_steps=%d sps=%.0f loss=%.4f "
                        "pol=%.4f val=%.4f ent=%.4f kl=%.4f "
                        "clip=%.4f ev=%.4f applied=%.2f%s",
                        step, env_steps_now, sps,
                        metrics_host.get("train/total_loss", float("nan")),
                        metrics_host.get("train/policy_loss", float("nan")),
                        metrics_host.get("train/value_loss", float("nan")),
                        metrics_host.get("train/entropy", float("nan")),
                        metrics_host.get("train/approx_kl", float("nan")),
                        metrics_host.get("train/clip_frac", float("nan")),
                        metrics_host.get("train/explained_variance", float("nan")),
                        metrics_host.get("train/update_applied", float("nan")),
                        env_tail,
                    )
                    self._log_wandb(metrics_host, step=env_steps_now)

                if step % eval_every_actor_steps == 0:
                    eval_metrics = self.evaluate()
                    if self.process_index == 0:
                        # Drop array-valued metrics (e.g. returns_per_env) from
                        # W&B logging — they'd be serialized as huge histograms.
                        scalar_eval = {
                            k: v for k, v in eval_metrics.items()
                            if np.ndim(v) == 0
                        }
                        self._log_wandb(
                            scalar_eval, step=int(self.loop_state.env_steps)
                        )

                        if cfg.checkpoint.keep_best:
                            metric_val = scalar_eval.get(cfg.checkpoint.best_metric)
                            if metric_val is not None and metric_val > self._best_metric_value:
                                self._best_metric_value = float(metric_val)
                                self.save_checkpoint(best=True)
                                logger.info(
                                    "[best] env_steps=%d %s=%.4f -> saved best/",
                                    int(self.loop_state.env_steps),
                                    cfg.checkpoint.best_metric,
                                    self._best_metric_value,
                                )

                if step % max(cfg.checkpoint.save_every, 1) == 0:
                    self.save_checkpoint()

            # Final checkpoint
            self.save_checkpoint()
        finally:
            self._finish_wandb()

    def evaluate(self) -> dict[str, Any]:
        """Run a deterministic evaluation and return aggregated metrics.

        Scalar metrics (return_iqm, return_mean, ...) come back as Python
        floats; ``returns_per_env`` comes back as a 1-D numpy array of
        per-episode returns, suitable for bootstrap CI.
        """
        eval_key = jax.random.fold_in(self.loop_state.rng_key, 0xE7A1)
        raw_metrics = self._eval_step_fn(
            self.loop_state.ac_params, self.carry.running_stats, eval_key
        )
        # Scalars -> float, 1-D arrays (returns_per_env) -> numpy.
        metrics: dict[str, Any] = {}
        for k, v in raw_metrics.items():
            arr = np.asarray(v)
            metrics[k] = float(arr) if arr.ndim == 0 else arr
        if self.process_index == 0:
            # Optional env-metric tail: append "k=v" for every ``eval/env_*``
            # key that the env exposes (e.g. success / success_easy / dist).
            env_tail_parts = [
                f"{k.replace('eval/env_', '')}={v:.4f}"
                for k, v in sorted(metrics.items())
                if k.startswith("eval/env_") and np.ndim(v) == 0
            ]
            env_tail = (" " + " ".join(env_tail_parts)) if env_tail_parts else ""
            logger.info(
                "[eval] env_steps=%d return_iqm=%.2f return_mean=%.2f +/- %.2f "
                "ep_len=%.1f%s",
                int(self.loop_state.env_steps),
                metrics["eval/return_iqm"],
                metrics["eval/return_mean"],
                metrics["eval/return_std"],
                metrics["eval/episode_length"],
                env_tail,
            )
        return metrics

    # -----------------------------------------------------------------------
    # Checkpointing
    # -----------------------------------------------------------------------

    def save_checkpoint(self, best: bool = False) -> Optional[Path]:
        """Save ActorCritic + optimizer + running_stats.

        If ``best=True``, write to ``{save_dir}/best/`` (overwriting prior best)
        and skip pruning so the best snapshot is never swept by keep_last.
        Otherwise write to ``{save_dir}/step_NNNNNNNN/`` as usual.

        Orbax handles the nnx params + optax state. Running stats are dumped as
        a small ``.npz`` alongside the orbax directory (keeps OrbaxManager
        untouched).
        """
        step = int(self.loop_state.actor_step)
        if best:
            target = self.checkpoints.directory / "best"
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
        else:
            target = self.checkpoints.directory / f"step_{step:08d}"

        # Bundle params + opt_state into a single pytree payload.
        payload = {
            "state": {
                "ac_params": nnx.to_pure_dict(self.loop_state.ac_params),
                "opt_state": self.loop_state.opt_state,
            },
            "runtime": {
                "actor_step": step,
                "env_steps": int(self.loop_state.env_steps),
                "gradient_updates": int(self.loop_state.gradient_updates),
                "rng_key": [
                    int(x) for x in jax.device_get(self.loop_state.rng_key).tolist()
                ],
            },
        }
        self.checkpoints.checkpointer.save(str(target), payload, force=True)
        self.checkpoints.checkpointer.wait_until_finished()

        # Running stats as .npz (simple, portable).
        target.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(target / "running_stats.npz"),
            count=np.asarray(self.carry.running_stats.count),
            mean=np.asarray(self.carry.running_stats.mean),
            m2=np.asarray(self.carry.running_stats.m2),
        )

        if not best:
            self.checkpoints._prune()
        return target

    def _restore_checkpoint(self, path: str | Path) -> None:
        path = Path(path).expanduser().resolve()

        # A template is required so Orbax preserves optax NamedTuple types on
        # restore; without it, opt_state comes back as plain dicts and
        # ``tx.update`` fails with ``'dict' object has no attribute 'mu'``.
        # StandardCheckpointer.restore signature: (directory, target=None, *, strict=True).
        template = {
            "state": {
                "ac_params": nnx.to_pure_dict(self.loop_state.ac_params),
                "opt_state": self.loop_state.opt_state,
            },
            "runtime": {
                "actor_step": 0,
                "env_steps": 0,
                "gradient_updates": 0,
                "rng_key": [0, 0],
            },
        }
        restored = self.checkpoints.checkpointer.restore(str(path), target=template)

        # Rebuild ac_params (nnx.State) from the restored pure dict.
        ac_state_template = nnx.state(self.actor_critic)
        nnx.replace_by_pure_dict(ac_state_template, restored["state"]["ac_params"])
        nnx.update(self.actor_critic, ac_state_template)
        _, ac_params = nnx.split(self.actor_critic)

        self.loop_state = self.loop_state.replace(
            ac_params=ac_params,
            opt_state=restored["state"]["opt_state"],
            actor_step=jnp.array(
                int(restored["runtime"]["actor_step"]), dtype=jnp.int32
            ),
            env_steps=jnp.array(
                int(restored["runtime"]["env_steps"]), dtype=jnp.int32
            ),
            gradient_updates=jnp.array(
                int(restored["runtime"]["gradient_updates"]), dtype=jnp.int32
            ),
            rng_key=jnp.asarray(
                restored["runtime"]["rng_key"], dtype=jnp.uint32
            ),
        )

        # Restore running stats if present.
        stats_path = path / "running_stats.npz"
        if stats_path.exists():
            data = np.load(stats_path)
            self.running_stats = RunningStats(
                count=jnp.asarray(data["count"], dtype=jnp.float32),
                mean=jnp.asarray(data["mean"], dtype=jnp.float32),
                m2=jnp.asarray(data["m2"], dtype=jnp.float32),
            )
            self.carry = self.carry.replace(running_stats=self.running_stats)

        logger.info("Resumed from %s (actor_step=%d)", path, int(self.loop_state.actor_step))

    # -----------------------------------------------------------------------
    # WandB
    # -----------------------------------------------------------------------

    def _init_wandb(self) -> None:
        if not self.cfg.wandb.enabled or self.process_index != 0:
            return
        try:
            wandb = importlib.import_module("wandb")
        except ImportError as exc:
            raise RuntimeError(
                "wandb logging is enabled but 'wandb' is not installed"
            ) from exc
        init_kwargs = {
            "project": self.cfg.wandb.project,
            "name": self.cfg.run_name,
            "config": self.cfg.asdict(),
            "mode": self.cfg.wandb.mode,
            "tags": list(self.cfg.wandb.tags),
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
