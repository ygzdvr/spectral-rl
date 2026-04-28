"""RL training configuration dataclasses.

See PLAN.md §5.6. Mirrors the pattern in ``src/stj/config/types.py`` so that
``BaseConfig.new / load / save`` work identically (OmegaConf-structured).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from stj.config import (
    BaseConfig,
    CheckpointConfig,
    ModelConfig,
    OptimizerConfig,
    PartitionConfig,
    SchedulerConfig,
    WandbConfig,
)


@dataclass
class RLDataConfig(BaseConfig):
    env_name: str = "ant"
    backend: Optional[str] = None            # mjx / spring / positional / generalized
    num_envs: int = 1024
    history_len: int = 32
    episode_length: int = 1001
    action_repeat: int = 1
    normalize_obs: bool = True
    obs_clip: float = 10.0
    reward_scaling: float = 1.0
    # Per-env constructor kwargs (e.g. ``{dense_reward: true}``). Passed
    # through ``env_bridge.create_env`` to the underlying JaxGCRL env class.
    # JaxGCRL envs default to sparse goal-conditioned reward, which flat PPO
    # cannot solve; set ``dense_reward: true`` for envs that support it.
    env_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class PPOConfig(BaseConfig):
    rollout_len: int = 128
    num_minibatches: int = 8
    k_epochs: int = 4
    clip_epsilon: float = 0.2
    value_clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    entropy_coef_end: float = 0.001
    gae_lambda: float = 0.95
    gamma: float = 0.99
    target_kl: float = 0.015                  # set negative to disable early-stop
    max_grad_norm: float = 0.5
    state_dependent_log_std: bool = True
    action_squash: bool = True                # tanh-squash actions to [-1, 1]
    normalize_advantages: bool = True


@dataclass
class RLEvalConfig(BaseConfig):
    eval_every_env_steps: int = 1_000_000
    num_eval_episodes: int = 32
    deterministic_eval: bool = True


@dataclass
class RLTrainConfig(BaseConfig):
    run_name: str = "rl-run"
    seed: int = 0
    total_env_steps: int = 100_000_000
    log_every: int = 10
    compute_dtype: str = "bf16"
    param_dtype: str = "fp32"
    optimizer_dtype: str = "fp32"

    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    data: RLDataConfig = field(default_factory=RLDataConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    eval: RLEvalConfig = field(default_factory=RLEvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @property
    def env_steps_per_actor_step(self) -> int:
        """Env steps collected per actor step (one rollout across all envs)."""
        return self.data.num_envs * self.ppo.rollout_len * self.data.action_repeat

    @property
    def total_actor_steps(self) -> int:
        if self.env_steps_per_actor_step <= 0:
            raise ValueError("env_steps_per_actor_step must be > 0")
        return max(1, self.total_env_steps // self.env_steps_per_actor_step)

    @property
    def transitions_per_rollout(self) -> int:
        return self.data.num_envs * self.ppo.rollout_len

    @property
    def minibatch_size(self) -> int:
        total = self.transitions_per_rollout
        if total % self.ppo.num_minibatches != 0:
            raise ValueError(
                f"transitions_per_rollout ({total}) must be divisible by "
                f"num_minibatches ({self.ppo.num_minibatches})"
            )
        return total // self.ppo.num_minibatches
