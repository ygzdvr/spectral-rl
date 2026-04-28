"""Vectorized rollout collection and GAE postprocessing.

Collects ``rollout_len`` timesteps from ``num_envs`` parallel environments via
``jax.lax.scan`` over the (env.step, actor forward, history update, stats update)
loop. After the scan, a bootstrap value ``V(final_history)`` is computed with
the critic and GAE advantages + returns are produced with truncation-aware
bootstrap.

See PLAN.md §5.2.
"""
from __future__ import annotations

from typing import Any

import flax
import jax
import jax.numpy as jnp

from .history import HistoryState, history_step
from .losses import compute_gae, sample_action
from .normalizer import RunningStats, normalize, update_stats


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@flax.struct.dataclass
class Transition:
    """One rollout timestep per env; stacked to (T, N, ...) via ``lax.scan``.

    ``pre_tanh`` is the raw Gaussian sample. We store it alongside the squashed
    action so PPO updates can recompute log-probs without invoking ``arctanh``
    (which is ill-conditioned near action = +/- 1). When ``action_squash=False``,
    ``pre_tanh == action`` by construction.
    """

    obs_history: jax.Array     # (..., K, obs_dim) -- policy input at this step
    action: jax.Array          # (..., action_dim) -- value sent to env.step
    pre_tanh: jax.Array        # (..., action_dim) -- raw Gaussian sample
    log_prob_old: jax.Array    # (...,)
    value_old: jax.Array       # (...,) -- V(obs_history) at this step
    reward: jax.Array          # (...,)
    done: jax.Array            # (...,) -- episode ended (termination OR truncation)
    truncation: jax.Array      # (...,) -- episode hit time limit


@flax.struct.dataclass
class RolloutBatch:
    """Full rollout + GAE outputs, ready for PPO minibatching."""

    obs_history: jax.Array     # (T, N, K, obs_dim)
    action: jax.Array          # (T, N, action_dim)
    pre_tanh: jax.Array        # (T, N, action_dim)
    log_prob_old: jax.Array    # (T, N)
    value_old: jax.Array       # (T, N)
    reward: jax.Array          # (T, N)
    done: jax.Array            # (T, N)
    truncation: jax.Array      # (T, N)
    advantages: jax.Array      # (T, N)
    returns: jax.Array         # (T, N)


@flax.struct.dataclass
class RolloutCarry:
    """Mutable-state carry passed between consecutive rollouts (training loop)."""

    env_state: Any                     # Brax state pytree
    history: HistoryState
    running_stats: RunningStats


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------


def collect_rollout(
    actor_critic,
    env,
    carry: RolloutCarry,
    key: jax.Array,
    *,
    rollout_len: int,
    normalize_obs: bool,
    obs_clip: float,
    action_squash: bool,
    gamma: float,
    gae_lambda: float,
    reward_scaling: float = 1.0,
) -> tuple[RolloutBatch, RolloutCarry]:
    """Collect one rollout of ``rollout_len`` timesteps and compute GAE.

    Args:
        actor_critic: ``ActorCritic`` module (already merged from graphdef/state).
        env: training-wrapped Brax env (accepts batched state).
        carry: previous RolloutCarry (env_state, history, running_stats). On the
            very first call, history should be seeded with the initial obs
            (see ``history.history_seed``) and running_stats should reflect any
            prior samples.
        key: PRNG key; split per rollout step internally.
        rollout_len: number of env steps to collect (T).
        normalize_obs: if True, divide (obs - mean) / std with clip.
        obs_clip: clip limit for normalization.
        action_squash: if True, actions are tanh-squashed; log-prob includes
            the tanh Jacobian correction.
        gamma: GAE discount.
        gae_lambda: GAE lambda.

    Returns:
        (batch, new_carry) — ``batch`` is (T, N, ...) with GAE advantages/returns;
        ``new_carry`` is the post-rollout state for chaining into the next rollout.
    """

    def step_fn(s, rng_step):
        env_state, history, stats = s

        # 1) Policy input = current history (contains obs_t at index K-1).
        policy_input = history.buffer

        # 2) Actor + critic forward.
        mean, log_std, value_old = actor_critic.forward_all(
            policy_input, deterministic=True
        )

        # 3) Sample action; keep pre_tanh for log-prob recomputation later.
        action, log_prob_old, pre_tanh = sample_action(
            mean, log_std, rng_step,
            squash=action_squash, deterministic=False,
        )

        # 4) Env step (batched; training.wrap handles auto-reset on done).
        new_env_state = env.step(env_state, action)
        # Apply reward scaling (constant multiplier) before storing. Useful
        # when an env's return magnitudes push PPO's value loss into dangerous
        # ranges (seen on arm_binpick_hard where |returns| ~ 600 caused NaN
        # in both bf16 and fp32 runs). Default 1.0 preserves original scale.
        reward = new_env_state.reward * reward_scaling
        done = new_env_state.done
        # Brax's EpisodeWrapper stashes truncation under info["truncation"].
        # If it's missing for any reason, fall back to zeros (defensive).
        truncation = new_env_state.info.get(
            "truncation", jnp.zeros_like(done)
        )

        # 5) Update running stats with the RAW next obs.
        new_obs_raw = new_env_state.obs
        new_stats = update_stats(stats, new_obs_raw)

        # 6) Normalize for the history buffer (policy sees normalized inputs).
        if normalize_obs:
            new_obs_normed = normalize(new_stats, new_obs_raw, clip=obs_clip)
        else:
            new_obs_normed = new_obs_raw

        # 7) Update history (zeros buffer on done, appends new obs at K-1).
        new_history = history_step(history, new_obs_normed, done)

        transition = Transition(
            obs_history=policy_input,
            action=action,
            pre_tanh=pre_tanh,
            log_prob_old=log_prob_old,
            value_old=value_old,
            reward=reward,
            done=done,
            truncation=truncation,
        )
        return (new_env_state, new_history, new_stats), transition

    # Split key into rollout_len sub-keys and scan.
    step_keys = jax.random.split(key, rollout_len)
    init_state = (carry.env_state, carry.history, carry.running_stats)
    (final_env_state, final_history, final_stats), rollout = jax.lax.scan(
        step_fn, init_state, step_keys
    )

    # 8) Bootstrap value at the end of the rollout.
    _, _, bootstrap_value = actor_critic.forward_all(
        final_history.buffer, deterministic=True
    )  # (N,)

    # 9) Compute GAE.
    values_with_bootstrap = jnp.concatenate(
        [rollout.value_old, bootstrap_value[None, :]], axis=0
    )  # (T + 1, N)
    advantages, returns = compute_gae(
        rewards=rollout.reward,
        values=values_with_bootstrap,
        dones=rollout.done,
        truncations=rollout.truncation,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    batch = RolloutBatch(
        obs_history=rollout.obs_history,
        action=rollout.action,
        pre_tanh=rollout.pre_tanh,
        log_prob_old=rollout.log_prob_old,
        value_old=rollout.value_old,
        reward=rollout.reward,
        done=rollout.done,
        truncation=rollout.truncation,
        advantages=advantages,
        returns=returns,
    )
    new_carry = RolloutCarry(
        env_state=final_env_state,
        history=final_history,
        running_stats=final_stats,
    )
    return batch, new_carry


# ---------------------------------------------------------------------------
# Minibatch construction
# ---------------------------------------------------------------------------


def flatten_time_and_env(batch: RolloutBatch) -> RolloutBatch:
    """Fold (T, N, ...) into (T * N, ...) for minibatch shuffling."""

    def _flat(x: jax.Array) -> jax.Array:
        return x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:])

    return RolloutBatch(
        obs_history=_flat(batch.obs_history),
        action=_flat(batch.action),
        pre_tanh=_flat(batch.pre_tanh),
        log_prob_old=_flat(batch.log_prob_old),
        value_old=_flat(batch.value_old),
        reward=_flat(batch.reward),
        done=_flat(batch.done),
        truncation=_flat(batch.truncation),
        advantages=_flat(batch.advantages),
        returns=_flat(batch.returns),
    )


def shuffle_and_split(
    batch: RolloutBatch, key: jax.Array, num_minibatches: int
) -> RolloutBatch:
    """Permute a flattened batch and reshape to (num_minibatches, mb_size, ...).

    Expects ``batch`` to already be flat over (T * N). Output leading dims are
    (num_minibatches, minibatch_size) so the caller can ``lax.scan`` over it.
    """
    total = batch.action.shape[0]
    if total % num_minibatches != 0:
        raise ValueError(
            f"batch size ({total}) must be divisible by num_minibatches "
            f"({num_minibatches})"
        )
    mb_size = total // num_minibatches
    perm = jax.random.permutation(key, total)

    def _reshape(x: jax.Array) -> jax.Array:
        y = x[perm]
        return y.reshape((num_minibatches, mb_size) + y.shape[1:])

    return RolloutBatch(
        obs_history=_reshape(batch.obs_history),
        action=_reshape(batch.action),
        pre_tanh=_reshape(batch.pre_tanh),
        log_prob_old=_reshape(batch.log_prob_old),
        value_old=_reshape(batch.value_old),
        reward=_reshape(batch.reward),
        done=_reshape(batch.done),
        truncation=_reshape(batch.truncation),
        advantages=_reshape(batch.advantages),
        returns=_reshape(batch.returns),
    )
