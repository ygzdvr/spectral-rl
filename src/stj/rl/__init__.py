"""Reinforcement learning module for STJ.

Online PPO with mixer-history policies over JaxGCRL environments. See PLAN.md
for the full research proposal and architecture.

Public API:
    from stj.rl import PPOTrainer, RLTrainConfig
    cfg = RLTrainConfig.load("configs/rl-ablations/ant-attn.yaml")
    trainer = PPOTrainer(cfg)
    trainer.train()
"""
from .config import PPOConfig, RLDataConfig, RLEvalConfig, RLTrainConfig
from .env_bridge import LEGAL_ENVS, create_env, wrap_for_training
from .history import HistoryState, history_seed, history_step, init_history
from .losses import (
    compute_gae,
    explained_variance,
    gaussian_entropy,
    gaussian_log_prob,
    ppo_policy_loss,
    ppo_value_loss,
    sample_action,
    tanh_gaussian_log_prob,
)
from .normalizer import RunningStats, init_stats, normalize, update_stats
from .policy import ActorCritic, MixerActor, MixerCritic, MixerTorso
from .ppo_trainer import PPOTrainer, RLLoopState
from .rollout import (
    RolloutBatch,
    RolloutCarry,
    Transition,
    collect_rollout,
    flatten_time_and_env,
    shuffle_and_split,
)

__all__ = [
    # config
    "PPOConfig",
    "RLDataConfig",
    "RLEvalConfig",
    "RLTrainConfig",
    # env
    "LEGAL_ENVS",
    "create_env",
    "wrap_for_training",
    # history
    "HistoryState",
    "history_seed",
    "history_step",
    "init_history",
    # losses / distributions
    "compute_gae",
    "explained_variance",
    "gaussian_entropy",
    "gaussian_log_prob",
    "ppo_policy_loss",
    "ppo_value_loss",
    "sample_action",
    "tanh_gaussian_log_prob",
    # normalizer
    "RunningStats",
    "init_stats",
    "normalize",
    "update_stats",
    # policy
    "ActorCritic",
    "MixerActor",
    "MixerCritic",
    "MixerTorso",
    # trainer
    "PPOTrainer",
    "RLLoopState",
    # rollout
    "RolloutBatch",
    "RolloutCarry",
    "Transition",
    "collect_rollout",
    "flatten_time_and_env",
    "shuffle_and_split",
]
