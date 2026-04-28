"""Deterministic policy evaluation.

Runs ``num_eval_episodes`` parallel episodes, freezes each env's return
contribution after its first ``done``, and reports IQM / mean / std / length.

Running stats are read-only during eval (no update).

See PLAN.md §15 for statistics conventions.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .history import history_seed, history_step, init_history
from .normalizer import RunningStats, normalize


def _interquartile_mean(sorted_vals: jax.Array) -> jax.Array:
    """Mean of the middle 50% of a 1D sorted array.

    For N elements, drops floor(N/4) from each end (same convention as
    ``rliable``). Safe for N < 4 (returns the full mean).
    """
    n = sorted_vals.shape[0]
    q_low = n // 4
    q_high = n - n // 4
    return jnp.mean(sorted_vals[q_low:q_high])


def run_evaluation(
    actor_critic,
    env,
    *,
    num_eval_episodes: int,
    history_len: int,
    obs_dim: int,
    episode_length: int,
    running_stats: RunningStats,
    key: jax.Array,
    normalize_obs: bool,
    obs_clip: float,
    action_squash: bool,
    deterministic: bool = True,
) -> dict[str, jax.Array]:
    """Evaluate ``actor_critic`` for one episode per env, report aggregate stats.

    Args:
        actor_critic: already-merged ActorCritic module.
        env: training-wrapped Brax env (accepts batched state).
        num_eval_episodes: number of parallel eval envs (= episodes counted).
        history_len: K.
        obs_dim: observation dimensionality.
        episode_length: Brax episode truncation limit; we scan this many steps.
            ``training.wrap`` guarantees every env terminates or truncates by
            then, so we will observe one ``done`` per env.
        running_stats: frozen stats from training; not updated.
        key: PRNG key.
        normalize_obs: whether to normalize inputs.
        obs_clip: normalization clip.
        action_squash: whether actions are tanh-squashed.
        deterministic: if True, use mode (``tanh(mean)`` or ``mean``); else sample.

    Returns:
        dict with ``eval/return_iqm``, ``eval/return_mean``, ``eval/return_std``,
        ``eval/return_min``, ``eval/return_max``, ``eval/episode_length``.
    """
    # Reset envs in parallel with independent keys.
    env_keys = jax.random.split(key, num_eval_episodes)
    env_state = env.reset(env_keys)
    initial_obs_raw = env_state.obs  # (num_eval_episodes, obs_dim)

    # Seed history with the initial (normalized) obs.
    if normalize_obs:
        initial_obs = normalize(running_stats, initial_obs_raw, clip=obs_clip)
    else:
        initial_obs = initial_obs_raw
    history = init_history(num_eval_episodes, history_len, obs_dim)
    history = history_seed(history, initial_obs)

    # Track per-env: cumulative return (frozen after first done), elapsed steps
    # until first done, and a 0/1 flag "has this env already finished?".
    init_return = jnp.zeros((num_eval_episodes,), dtype=jnp.float32)
    init_length = jnp.zeros((num_eval_episodes,), dtype=jnp.float32)
    init_done = jnp.zeros((num_eval_episodes,), dtype=jnp.float32)

    def step_fn(carry, step_key):
        env_state, history, ret, length, ep_done = carry

        policy_input = history.buffer
        mean, log_std, _ = actor_critic.forward_all(
            policy_input, deterministic=True
        )

        if deterministic:
            # Mode of the policy.
            action = jnp.tanh(mean) if action_squash else mean
        else:
            # Sample from the (tanh-squashed) Gaussian with per-step key from xs.
            std = jnp.exp(log_std)
            action_raw = mean + std * jax.random.normal(
                step_key, mean.shape, dtype=mean.dtype
            )
            action = jnp.tanh(action_raw) if action_squash else action_raw

        new_env_state = env.step(env_state, action)
        reward = new_env_state.reward
        done = new_env_state.done.astype(jnp.float32)

        # Freeze contributions from envs that have already finished one episode.
        active = 1.0 - ep_done
        ret = ret + reward * active
        length = length + active
        # An env "finishes" on the first done it sees.
        ep_done = jnp.minimum(jnp.array(1.0), ep_done + done * active)

        # Update history regardless — once ep_done=1 we ignore the policy's
        # output anyway, but keeping the buffer sane is cheap.
        new_obs_raw = new_env_state.obs
        if normalize_obs:
            new_obs_normed = normalize(running_stats, new_obs_raw, clip=obs_clip)
        else:
            new_obs_normed = new_obs_raw
        new_history = history_step(history, new_obs_normed, new_env_state.done)

        # Emit per-step env metrics gated by the pre-step active mask, so an
        # env that has already terminated does not contribute to its summary.
        # Only keep (num_envs,)-shaped entries (same filter as training log).
        per_step_env = {
            k: v * active
            for k, v in new_env_state.metrics.items()
            if hasattr(v, "shape") and v.ndim >= 1
        }
        return (new_env_state, new_history, ret, length, ep_done), per_step_env

    # Pre-split keys for each step. In deterministic mode these are unused but
    # keeping the xs structure constant keeps the scan trace simple.
    step_keys = jax.random.split(key, episode_length)
    init_carry = (env_state, history, init_return, init_length, init_done)
    (_, _, final_return, final_length, _), env_metrics_over_time = jax.lax.scan(
        step_fn, init_carry, step_keys
    )

    sorted_returns = jnp.sort(final_return)
    iqm = _interquartile_mean(sorted_returns)

    # Per-env mean of each env metric over the env's own active episode.
    # Divide by max(length, 1) so an env that terminated on step 0 doesn't NaN.
    safe_length = jnp.maximum(final_length, 1.0)
    eval_env_metrics: dict[str, jax.Array] = {}
    for k, v_over_time in env_metrics_over_time.items():
        # Absolute sum per env = "timesteps with metric=1" over the episode.
        # Averaged across envs -> this matches Wang et al. 2025's convention
        # of reporting "time near goal" as an integer-scale count (e.g. their
        # arm_binpick_hard y-axis spans [0, 250]).
        per_env_sum = jnp.sum(v_over_time, axis=0)
        per_env_frac = per_env_sum / safe_length
        eval_env_metrics[f"eval/env_{k}"] = jnp.mean(per_env_frac)
        eval_env_metrics[f"eval/env_{k}_steps"] = jnp.mean(per_env_sum)

        # Time-to-first-target for binary success-like metrics. We detect
        # "binary-ness" by name prefix (``success`` / ``success_easy`` /
        # ``success_hard``) to avoid binarizing continuous fields like
        # ``dist`` with an arbitrary threshold.
        # - ``first_hit_step``: 0-indexed step of first active-step hit;
        #   capped at ``episode_length`` when the env never hit in its
        #   active window. Lower = faster policy.
        # - ``hit_rate``: fraction of envs that EVER hit during their
        #   active episode (binary event, not time-integrated).
        if k.startswith("success"):
            is_hit_ot = (v_over_time > 0.5).astype(jnp.int32)
            any_hit = jnp.any(is_hit_ot > 0, axis=0)  # (num_envs,)
            first_hit = jnp.argmax(is_hit_ot, axis=0)  # (num_envs,)
            first_hit = jnp.where(
                any_hit, first_hit, jnp.int32(episode_length)
            )
            eval_env_metrics[f"eval/env_{k}_time_to_first"] = jnp.mean(
                first_hit.astype(jnp.float32)
            )
            eval_env_metrics[f"eval/env_{k}_hit_rate"] = jnp.mean(
                any_hit.astype(jnp.float32)
            )

    # NOTE: ``returns_per_env`` is a ``(num_eval_episodes,)`` array — the only
    # non-scalar metric returned. Callers that log to scalar sinks (e.g. W&B)
    # should filter it out; callers wanting bootstrap CIs (e.g. eval_policy.py)
    # consume it via ``stats.iqm_with_ci``.
    return {
        "eval/return_iqm": iqm,
        "eval/return_mean": jnp.mean(final_return),
        "eval/return_std": jnp.std(final_return),
        "eval/return_min": jnp.min(final_return),
        "eval/return_max": jnp.max(final_return),
        "eval/episode_length": jnp.mean(final_length),
        "eval/returns_per_env": final_return,
        **eval_env_metrics,
    }
