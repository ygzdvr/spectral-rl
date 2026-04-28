"""End-to-end PPO smoke test.

Monkeypatches the env_bridge functions referenced from ``stj.rl.ppo_trainer``
with a lightweight synthetic env. This lets the test run without installing
Brax/MJX while exercising every code path the trainer touches during one or
more actor steps: rollout scan, GAE, advantage normalization, jit-compiled
nested scan for (epochs x minibatches), optax update, metric collection,
and final checkpoint save.

See PLAN.md §7 (pilot gate) and §11 (success criteria).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fake batched env (mimics a brax.envs.training.wrap'd env)
# ---------------------------------------------------------------------------


@flax.struct.dataclass
class _FakeEnvState:
    obs: jnp.ndarray          # (N, obs_dim)
    reward: jnp.ndarray       # (N,)
    done: jnp.ndarray         # (N,)
    info: dict                # {"truncation": (N,)}
    step: jnp.ndarray         # (N,) int32 step counter
    metrics: dict             # env-exposed per-env scalars; empty for fake env


class _FakeEnv:
    """Minimal batched env presenting the interface PPOTrainer expects.

    The dynamics are intentionally trivial (obs drifts by a small fraction of
    the action; reward penalizes obs magnitude). Episodes terminate via
    truncation at ``episode_length`` steps, matching Brax's EpisodeWrapper.
    """

    def __init__(self, obs_dim: int, action_dim: int, episode_length: int):
        self.observation_size = obs_dim
        self.action_size = action_dim
        self.episode_length = episode_length
        self._obs_dim = obs_dim
        self._action_dim = action_dim

    def reset(self, keys: jax.Array) -> _FakeEnvState:
        n = keys.shape[0]
        # keys has shape (N, 2); use keys[0] as seed for a batched normal.
        obs = jax.random.normal(keys[0], (n, self._obs_dim))
        return _FakeEnvState(
            obs=obs,
            reward=jnp.zeros((n,)),
            done=jnp.zeros((n,), dtype=jnp.int32),
            info={"truncation": jnp.zeros((n,), dtype=jnp.int32)},
            step=jnp.zeros((n,), dtype=jnp.int32),
            metrics={},
        )

    def step(self, state: _FakeEnvState, action: jax.Array) -> _FakeEnvState:
        # Couple the first min(obs_dim, action_dim) coords of obs to the action.
        n = min(self._obs_dim, self._action_dim)
        new_obs = state.obs.at[:, :n].add(0.01 * action[:, :n])
        reward = -jnp.mean(jnp.square(new_obs), axis=-1)
        step = state.step + 1
        # Truncate at episode_length; Brax-style auto-reset on done.
        truncated = (step >= self.episode_length).astype(jnp.int32)
        done = truncated
        reset_obs = jnp.zeros_like(new_obs)
        new_obs = jnp.where(done[:, None], reset_obs, new_obs)
        step = jnp.where(done, 0, step)
        return _FakeEnvState(
            obs=new_obs,
            reward=reward,
            done=done,
            info={"truncation": truncated},
            step=step,
            metrics={},
        )


def _fake_create_env(env_name: str, backend: Any = None) -> _FakeEnv:
    # Small obs/action dims keep the test fast but give the mixer real work.
    return _FakeEnv(obs_dim=8, action_dim=4, episode_length=16)


def _fake_wrap_for_training(env: _FakeEnv, *, episode_length: int, action_repeat: int) -> _FakeEnv:
    # FakeEnv is already batched and auto-resets; no wrapping needed.
    return env


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------


def _make_tiny_cfg(tmp_path: Path):
    """A tiny but complete RLTrainConfig that exercises every trainer path."""
    from stj.rl import RLTrainConfig

    return RLTrainConfig.new(
        run_name="smoke",
        seed=0,
        # 512 total env steps / (num_envs=8 * rollout_len=16) = 4 actor steps.
        total_env_steps=512,
        log_every=1,
        compute_dtype="bf16",
        model={
            "d_model": 16,
            "n_layers": 1,
            "n_heads": 4,
            "max_sequence_length": 8,
            "mlp_ratio": 2.0,
            "block_type": "attn",
            "rope": False,
            "alibi": False,
        },
        optimizer={
            "learning_rate": 3.0e-4,
            "weight_decay": 0.0,
            "beta1": 0.9,
            "beta2": 0.999,
            "eps": 1.0e-5,
            "max_grad_norm": 0.5,
        },
        scheduler={
            "scheduler_type": "linear",
            "warmup_steps": 1,
            "min_lr_ratio": 0.1,
        },
        ppo={
            "rollout_len": 16,
            "num_minibatches": 4,
            "k_epochs": 2,
            "clip_epsilon": 0.2,
            "value_clip_epsilon": 0.2,
            "value_coef": 0.5,
            "entropy_coef": 0.01,
            "entropy_coef_end": 0.001,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "max_grad_norm": 0.5,
            "state_dependent_log_std": True,
            "action_squash": True,
            "normalize_advantages": True,
        },
        data={
            "env_name": "ant",     # ignored by fake
            "num_envs": 8,
            "history_len": 8,
            "episode_length": 16,
            "action_repeat": 1,
            "normalize_obs": True,
            "obs_clip": 10.0,
        },
        checkpoint={
            "save_dir": str(tmp_path / "runs"),
            "save_every": 100,     # don't mid-train checkpoint in the smoke test
            "keep_last": 2,
        },
        eval={
            "eval_every_env_steps": 1_000_000,  # push past total to skip eval
            "num_eval_episodes": 4,
            "deterministic_eval": True,
        },
        wandb={"enabled": False},
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _patch_env_bridge(monkeypatch):
    """Replace create_env / wrap_for_training in the trainer's namespace."""
    monkeypatch.setattr("stj.rl.ppo_trainer.create_env", _fake_create_env)
    monkeypatch.setattr(
        "stj.rl.ppo_trainer.wrap_for_training", _fake_wrap_for_training
    )


def test_ppo_smoke_advances_loop_state(tmp_path: Path, monkeypatch):
    """Running ``PPOTrainer.train()`` advances actor_step, env_steps, gradient_updates."""
    _patch_env_bridge(monkeypatch)
    from stj.rl import PPOTrainer

    cfg = _make_tiny_cfg(tmp_path)
    trainer = PPOTrainer(cfg)

    initial_actor = int(trainer.loop_state.actor_step)
    initial_env = int(trainer.loop_state.env_steps)
    initial_grad = int(trainer.loop_state.gradient_updates)
    assert initial_actor == 0
    assert initial_env == 0
    assert initial_grad == 0

    trainer.train()

    final_actor = int(trainer.loop_state.actor_step)
    final_env = int(trainer.loop_state.env_steps)
    final_grad = int(trainer.loop_state.gradient_updates)

    assert final_actor == cfg.total_actor_steps, (
        f"expected {cfg.total_actor_steps} actor steps, got {final_actor}"
    )
    # env_steps = actor_steps * num_envs * rollout_len * action_repeat.
    assert final_env == final_actor * cfg.env_steps_per_actor_step
    # gradient_updates = actor_steps * k_epochs * num_minibatches.
    assert final_grad == final_actor * cfg.ppo.k_epochs * cfg.ppo.num_minibatches

    # At least one checkpoint was written (the final one).
    ckpt = trainer.checkpoints.latest_checkpoint()
    assert ckpt is not None and ckpt.exists(), "no checkpoint persisted"


def test_ppo_smoke_metrics_finite(tmp_path: Path, monkeypatch):
    """One actor step produces finite PPO metrics with the expected keys."""
    _patch_env_bridge(monkeypatch)
    from stj.rl import PPOTrainer

    cfg = _make_tiny_cfg(tmp_path)
    trainer = PPOTrainer(cfg)

    key = trainer.loop_state.rng_key
    new_loop_state, new_carry, metrics = trainer._actor_step_fn(
        trainer.loop_state, trainer.carry, key
    )

    metrics_host = {k: float(np.asarray(v)) for k, v in metrics.items()}
    for k, v in metrics_host.items():
        assert np.isfinite(v), f"metric {k!r} is not finite: {v}"

    # Load-bearing keys used by the W&B dashboard + paper figures.
    expected = {
        "train/policy_loss",
        "train/value_loss",
        "train/entropy",
        "train/approx_kl",
        "train/total_loss",
        "train/clip_frac",
        "train/ratio_mean",
        "train/explained_variance",
        "rollout/mean_reward",
        "rollout/done_frac",
        "rollout/truncation_frac",
        "rollout/advantage_mean",
        "rollout/advantage_std",
        "rollout/return_mean",
        "rollout/value_mean",
        "entropy_coef",
        "learning_rate",
    }
    missing = expected - metrics_host.keys()
    assert not missing, f"missing metrics: {missing}"


def test_ppo_smoke_params_change(tmp_path: Path, monkeypatch):
    """After an actor step, at least one parameter leaf has changed."""
    _patch_env_bridge(monkeypatch)
    from stj.rl import PPOTrainer

    cfg = _make_tiny_cfg(tmp_path)
    trainer = PPOTrainer(cfg)

    before = jax.tree.leaves(trainer.loop_state.ac_params)
    key = trainer.loop_state.rng_key
    new_loop_state, _, _ = trainer._actor_step_fn(
        trainer.loop_state, trainer.carry, key
    )
    after = jax.tree.leaves(new_loop_state.ac_params)

    max_delta = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(before, after)
        if a.shape == b.shape
    )
    assert max_delta > 0, "no parameter changed after one actor step"


def test_ppo_smoke_checkpoint_restore_round_trip(tmp_path: Path, monkeypatch):
    """Save a checkpoint, re-init a trainer, restore — loop state matches."""
    _patch_env_bridge(monkeypatch)
    from stj.rl import PPOTrainer

    cfg = _make_tiny_cfg(tmp_path)
    trainer = PPOTrainer(cfg)
    trainer.train()
    saved_actor_step = int(trainer.loop_state.actor_step)
    saved_env_steps = int(trainer.loop_state.env_steps)

    # Build a fresh trainer — its constructor auto-picks up the latest ckpt.
    trainer2 = PPOTrainer(cfg)
    assert int(trainer2.loop_state.actor_step) == saved_actor_step
    assert int(trainer2.loop_state.env_steps) == saved_env_steps

    # The restored opt_state must still be usable by optax.update — the real
    # regression guard against losing NamedTuple types through Orbax.
    grads = jax.tree.map(jnp.zeros_like, trainer2.loop_state.ac_params)
    updates, _ = trainer2.tx.update(
        grads, trainer2.loop_state.opt_state, trainer2.loop_state.ac_params
    )
    # If opt_state had been a dict, tx.update would raise AttributeError on .mu.
    assert updates is not None
