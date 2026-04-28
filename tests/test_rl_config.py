"""Config round-trip, override, and derived-property tests for ``stj.rl.config``."""
from __future__ import annotations

from pathlib import Path

import pytest

from stj.rl import PPOConfig, RLDataConfig, RLEvalConfig, RLTrainConfig


# ---------------------------------------------------------------------------
# Defaults + construction
# ---------------------------------------------------------------------------


def test_rltrainconfig_new_and_defaults():
    cfg = RLTrainConfig.new()
    assert cfg.run_name == "rl-run"
    assert cfg.seed == 0
    assert cfg.total_env_steps == 100_000_000
    assert cfg.log_every == 10
    # Nested defaults present.
    assert cfg.data.num_envs == 1024
    assert cfg.data.history_len == 32
    assert cfg.ppo.rollout_len == 128
    assert cfg.ppo.num_minibatches == 8
    assert cfg.ppo.k_epochs == 4
    assert cfg.ppo.clip_epsilon == 0.2
    assert cfg.ppo.action_squash is True
    assert cfg.ppo.state_dependent_log_std is True
    assert cfg.eval.num_eval_episodes == 32
    assert cfg.eval.deterministic_eval is True


def test_nested_dict_override_via_new():
    cfg = RLTrainConfig.new(
        run_name="override",
        total_env_steps=5_000_000,
        ppo={"k_epochs": 6, "num_minibatches": 16, "clip_epsilon": 0.1},
        model={"d_model": 192, "n_layers": 3, "block_type": "stu"},
        data={"env_name": "humanoid", "num_envs": 512, "history_len": 64},
        eval={"num_eval_episodes": 64, "deterministic_eval": False},
    )
    assert cfg.run_name == "override"
    assert cfg.total_env_steps == 5_000_000
    assert cfg.ppo.k_epochs == 6
    assert cfg.ppo.num_minibatches == 16
    assert cfg.ppo.clip_epsilon == 0.1
    assert cfg.model.d_model == 192
    assert cfg.model.n_layers == 3
    assert str(cfg.model.block_type) == "stu"
    assert cfg.data.env_name == "humanoid"
    assert cfg.data.num_envs == 512
    assert cfg.data.history_len == 64
    assert cfg.eval.num_eval_episodes == 64
    assert cfg.eval.deterministic_eval is False


# ---------------------------------------------------------------------------
# Round-trip (save -> load)
# ---------------------------------------------------------------------------


def test_save_load_round_trip(tmp_path: Path):
    cfg = RLTrainConfig.new(
        run_name="roundtrip",
        total_env_steps=20_000_000,
        model={"d_model": 96, "n_layers": 2, "block_type": "mamba"},
        data={"env_name": "arm_grasp", "backend": "mjx", "history_len": 16},
        ppo={"k_epochs": 3, "num_minibatches": 4},
        wandb={"enabled": True, "mode": "offline", "tags": ["rl", "roundtrip"]},
    )
    path = tmp_path / "rt.yaml"
    cfg.save(path)

    restored = RLTrainConfig.load(path)
    assert restored.run_name == "roundtrip"
    assert restored.total_env_steps == 20_000_000
    assert restored.model.d_model == 96
    assert restored.model.n_layers == 2
    assert str(restored.model.block_type) == "mamba"
    assert restored.data.env_name == "arm_grasp"
    assert restored.data.backend == "mjx"
    assert restored.data.history_len == 16
    assert restored.ppo.k_epochs == 3
    assert restored.ppo.num_minibatches == 4
    assert restored.wandb.enabled is True
    assert restored.wandb.mode == "offline"
    assert list(restored.wandb.tags) == ["rl", "roundtrip"]


def test_cli_overrides_on_load(tmp_path: Path):
    cfg = RLTrainConfig.new()
    path = tmp_path / "base.yaml"
    cfg.save(path)

    restored = RLTrainConfig.load(
        path,
        overrides=[
            "total_env_steps=7777",
            "ppo.k_epochs=9",
            "data.num_envs=128",
            "checkpoint.save_dir=/tmp/override",
        ],
    )
    assert restored.total_env_steps == 7777
    assert restored.ppo.k_epochs == 9
    assert restored.data.num_envs == 128
    assert restored.checkpoint.save_dir == "/tmp/override"


# ---------------------------------------------------------------------------
# Derived properties
# ---------------------------------------------------------------------------


def test_env_steps_per_actor_step():
    cfg = RLTrainConfig.new(
        ppo={"rollout_len": 128}, data={"num_envs": 1024, "action_repeat": 1},
    )
    assert cfg.env_steps_per_actor_step == 1024 * 128 * 1

    cfg2 = RLTrainConfig.new(
        ppo={"rollout_len": 64}, data={"num_envs": 256, "action_repeat": 4},
    )
    assert cfg2.env_steps_per_actor_step == 256 * 64 * 4


def test_total_actor_steps_floor_div():
    cfg = RLTrainConfig.new(
        total_env_steps=10_000_000,
        ppo={"rollout_len": 128}, data={"num_envs": 1024},
    )
    # 10_000_000 // 131_072 == 76
    assert cfg.total_actor_steps == 76

    # Very small total: clamped to >= 1.
    cfg_small = RLTrainConfig.new(
        total_env_steps=100,
        ppo={"rollout_len": 128}, data={"num_envs": 1024},
    )
    assert cfg_small.total_actor_steps == 1


def test_transitions_per_rollout_and_minibatch_size():
    cfg = RLTrainConfig.new(
        ppo={"rollout_len": 128, "num_minibatches": 8}, data={"num_envs": 1024},
    )
    assert cfg.transitions_per_rollout == 1024 * 128
    assert cfg.minibatch_size == 1024 * 128 // 8


def test_minibatch_size_divisibility_check():
    cfg = RLTrainConfig.new(
        ppo={"rollout_len": 100, "num_minibatches": 7}, data={"num_envs": 128},
    )
    with pytest.raises(ValueError, match="divisible"):
        _ = cfg.minibatch_size


def test_env_steps_per_actor_step_zero_guard():
    cfg = RLTrainConfig.new(
        ppo={"rollout_len": 0}, data={"num_envs": 1024, "action_repeat": 1},
    )
    with pytest.raises(ValueError, match="must be > 0"):
        _ = cfg.total_actor_steps
