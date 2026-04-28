"""PPO loss components and policy-distribution utilities.

See PLAN.md §5.2.

All losses operate on flat batches (batch dim only; caller reshapes minibatches).
Shapes:
    log_prob, advantage, return: (B,)
    value_new, value_old:        (B,)
    mean, log_std:               (B, action_dim)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Gaussian policy utilities
# ---------------------------------------------------------------------------


def gaussian_log_prob(x: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
    """Log probability of ``x`` under independent diagonal Gaussians.

    Args:
        x:       (..., action_dim)
        mean:    (..., action_dim)
        log_std: (..., action_dim)
    Returns:
        (...,)  log-prob summed over action_dim.
    """
    var = jnp.exp(2.0 * log_std)
    per_dim = -0.5 * (jnp.square(x - mean) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    return per_dim.sum(axis=-1)


def tanh_gaussian_log_prob(
    pre_tanh: jax.Array, mean: jax.Array, log_std: jax.Array
) -> jax.Array:
    """Log-prob of ``tanh(pre_tanh)`` where ``pre_tanh ~ N(mean, exp(log_std))``.

    Uses the numerically stable form of ``log(1 - tanh(x)^2)``:
        log(1 - tanh(x)^2) = 2 * (log 2 - x - softplus(-2x))

    Args:
        pre_tanh: the unsquashed sample (..., action_dim)
        mean:     (..., action_dim)
        log_std:  (..., action_dim)
    Returns:
        (...,) log-prob of the squashed action.
    """
    base = gaussian_log_prob(pre_tanh, mean, log_std)
    correction = 2.0 * (
        jnp.log(2.0) - pre_tanh - jax.nn.softplus(-2.0 * pre_tanh)
    )
    return base - correction.sum(axis=-1)


def gaussian_entropy(log_std: jax.Array) -> jax.Array:
    """Differential entropy of a diagonal Gaussian summed over action_dim.

    Note this is the entropy of the pre-squash Gaussian. The squashed
    distribution's true entropy has no closed form; the Gaussian entropy is the
    standard PPO proxy (also used by Brax, Stable-Baselines3, and CleanRL).
    """
    return (log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e)).sum(axis=-1)


def sample_action(
    mean: jax.Array,
    log_std: jax.Array,
    key: jax.Array,
    *,
    squash: bool = True,
    deterministic: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample an action from a diagonal Gaussian, optionally tanh-squashed.

    Returns ``(action, log_prob, pre_tanh)``. ``pre_tanh`` is returned so the
    caller can re-compute log-probs later during PPO updates.
    """
    std = jnp.exp(log_std)
    noise = jax.random.normal(key, mean.shape, dtype=mean.dtype)
    pre_tanh = jnp.where(deterministic, mean, mean + std * noise)
    if squash:
        action = jnp.tanh(pre_tanh)
        log_prob = tanh_gaussian_log_prob(pre_tanh, mean, log_std)
    else:
        action = pre_tanh
        log_prob = gaussian_log_prob(pre_tanh, mean, log_std)
    return action, log_prob, pre_tanh


# ---------------------------------------------------------------------------
# GAE
# ---------------------------------------------------------------------------


def compute_gae(
    rewards: jax.Array,       # (T, B)
    values: jax.Array,        # (T + 1, B) -- includes bootstrap value at index T
    dones: jax.Array,         # (T, B) bool/float
    truncations: jax.Array,   # (T, B) bool/float -- subset of dones
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Generalized Advantage Estimation with truncation-aware bootstrap.

    Semantics (Brax-style):
        ``done=1 & truncation=0`` -> hard termination; zero bootstrap.
        ``done=1 & truncation=1`` -> time-limit truncation; KEEP bootstrap.
        ``done=0``                -> propagate normally.

    Returns:
        advantages: (T, B)
        returns:    (T, B) = advantages + values[:-1]
    """
    rewards = rewards.astype(jnp.float32)
    values = values.astype(jnp.float32)
    dones = dones.astype(jnp.float32)
    truncations = truncations.astype(jnp.float32)

    # "hard terminal" means we stop bootstrapping
    hard_terminal = dones * (1.0 - truncations)     # (T, B)
    not_terminal = 1.0 - hard_terminal              # (T, B)

    v_t = values[:-1]                                # (T, B)
    v_tp1 = values[1:]                               # (T, B)

    def step(gae_next, inputs):
        r, vt, vtp1, nt = inputs
        delta = r + gamma * vtp1 * nt - vt
        gae = delta + gamma * gae_lambda * nt * gae_next
        return gae, gae

    _, advantages = jax.lax.scan(
        step,
        init=jnp.zeros_like(rewards[-1]),
        xs=(rewards, v_t, v_tp1, not_terminal),
        reverse=True,
    )
    returns = advantages + v_t
    return advantages, returns


# ---------------------------------------------------------------------------
# PPO objective terms
# ---------------------------------------------------------------------------


def ppo_policy_loss(
    log_prob_new: jax.Array,       # (B,)
    log_prob_old: jax.Array,       # (B,)
    advantages: jax.Array,         # (B,)
    clip_epsilon: float,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Clipped surrogate policy loss.

    ratio = exp(log_pi_new - log_pi_old).
    Returns (loss, metrics_dict). Metrics include approx_kl, clip_frac.
    """
    ratio = jnp.exp(log_prob_new - log_prob_old)
    surr1 = ratio * advantages
    surr2 = jnp.clip(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    loss = -jnp.mean(jnp.minimum(surr1, surr2))

    clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > clip_epsilon).astype(jnp.float32))
    # Schulman 2020: approx KL = mean((ratio - 1) - log ratio); more stable than
    # mean(log_pi_old - log_pi_new) for small KLs.
    approx_kl = jnp.mean((ratio - 1.0) - (log_prob_new - log_prob_old))
    return loss, {
        "policy_loss": loss,
        "ratio_mean": jnp.mean(ratio),
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
    }


def ppo_value_loss(
    value_new: jax.Array,          # (B,)
    value_old: jax.Array,          # (B,)
    returns: jax.Array,            # (B,)
    clip_epsilon: float,
) -> jax.Array:
    """Clipped value loss (TD3-style): max over unclipped and clipped SE.

    Setting ``clip_epsilon`` large (or inf) effectively disables clipping.
    """
    v_clipped = value_old + jnp.clip(
        value_new - value_old, -clip_epsilon, clip_epsilon
    )
    loss_unclipped = jnp.square(value_new - returns)
    loss_clipped = jnp.square(v_clipped - returns)
    return 0.5 * jnp.mean(jnp.maximum(loss_unclipped, loss_clipped))


def explained_variance(values: jax.Array, returns: jax.Array) -> jax.Array:
    """Fraction of return variance explained by the value estimate.

    Standard diagnostic: should trend from ~0 to 1 as training progresses.
    """
    var_returns = jnp.var(returns)
    return 1.0 - jnp.var(returns - values) / (var_returns + 1e-8)
