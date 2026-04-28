"""Tests for PPO loss components and distribution utilities."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from stj.rl import (
    compute_gae,
    explained_variance,
    gaussian_entropy,
    gaussian_log_prob,
    ppo_policy_loss,
    ppo_value_loss,
    sample_action,
    tanh_gaussian_log_prob,
)


# ---------------------------------------------------------------------------
# Gaussian log-prob + entropy
# ---------------------------------------------------------------------------


def test_gaussian_log_prob_summed_over_action_dim():
    # Standard normal: log p(0)_per_dim = -0.5 * log(2π), summed over 4 dims.
    mean = jnp.zeros((3, 4))
    log_std = jnp.zeros((3, 4))
    lp = gaussian_log_prob(jnp.zeros((3, 4)), mean, log_std)
    expected = 4 * (-0.5 * jnp.log(2 * jnp.pi))
    assert bool(jnp.allclose(lp, expected))


def test_gaussian_log_prob_at_half_sigma():
    mean = jnp.zeros((1, 4))
    log_std = jnp.zeros((1, 4))
    x = jnp.ones((1, 4)) * 0.5
    lp = gaussian_log_prob(x, mean, log_std)
    # per-dim: -0.5*(0.25 + 0 + log(2π)); summed over 4 dims.
    expected = 4 * (-0.5 * (0.25 + jnp.log(2 * jnp.pi)))
    assert bool(jnp.allclose(lp, expected))


def test_tanh_correction_vanishes_at_pretanh_zero():
    # log(1 - tanh(0)^2) = log 1 = 0 — so tanh lp equals base lp at x=0.
    mean = jnp.zeros((3, 4))
    log_std = jnp.zeros((3, 4))
    pre_tanh = jnp.zeros((3, 4))
    base = gaussian_log_prob(pre_tanh, mean, log_std)
    tlp = tanh_gaussian_log_prob(pre_tanh, mean, log_std)
    assert bool(jnp.allclose(base, tlp))


def test_tanh_correction_produces_larger_log_prob():
    """Change-of-variables: log p_action(a) = log p_gauss(x) - log(1 - tanh^2(x)).
    Since ``log(1 - tanh^2) <= 0``, subtracting it makes tlp >= base."""
    mean = jnp.zeros((3, 4))
    log_std = jnp.zeros((3, 4))
    pre_tanh = jnp.array([[0.5, -0.3, 1.0, -1.5]] * 3)
    base = gaussian_log_prob(pre_tanh, mean, log_std)
    tlp = tanh_gaussian_log_prob(pre_tanh, mean, log_std)
    assert bool(jnp.all(tlp >= base - 1e-6))


def test_gaussian_entropy_standard_normal():
    log_std = jnp.zeros((4,))
    H = gaussian_entropy(log_std)
    expected = 4 * 0.5 * jnp.log(2 * jnp.pi * jnp.e)
    assert bool(jnp.allclose(H, expected))


def test_gaussian_entropy_monotone_in_log_std():
    low = gaussian_entropy(jnp.zeros((4,)))
    high = gaussian_entropy(jnp.ones((4,)))
    assert float(high) > float(low)


# ---------------------------------------------------------------------------
# sample_action
# ---------------------------------------------------------------------------


def test_sample_action_deterministic_returns_mode():
    mean = jnp.ones((5, 3)) * 0.5
    log_std = jnp.zeros((5, 3))
    a, lp, pre = sample_action(
        mean, log_std, jax.random.PRNGKey(0), squash=True, deterministic=True
    )
    # pre_tanh == mean; action == tanh(mean).
    assert bool(jnp.allclose(pre, mean))
    assert bool(jnp.allclose(a, jnp.tanh(mean)))
    assert a.shape == (5, 3) and lp.shape == (5,)


def test_sample_action_stochastic_produces_finite_shapes():
    mean = jnp.zeros((5, 3))
    log_std = jnp.zeros((5, 3))
    a, lp, pre = sample_action(
        mean, log_std, jax.random.PRNGKey(0), squash=True, deterministic=False
    )
    assert a.shape == (5, 3) and lp.shape == (5,) and pre.shape == (5, 3)
    assert bool(jnp.all(jnp.isfinite(a)))
    assert bool(jnp.all(jnp.isfinite(lp)))


def test_sample_action_no_squash_returns_raw():
    mean = jnp.ones((3, 2)) * 0.5
    log_std = jnp.zeros((3, 2))
    a, _, pre = sample_action(
        mean, log_std, jax.random.PRNGKey(0), squash=False, deterministic=True
    )
    assert bool(jnp.allclose(a, mean))
    assert bool(jnp.allclose(pre, mean))


# ---------------------------------------------------------------------------
# PPO policy loss
# ---------------------------------------------------------------------------


def test_ppo_policy_loss_ratio_one():
    lp = jnp.zeros((10,))
    adv = jnp.ones((10,))
    loss, metrics = ppo_policy_loss(lp, lp, adv, clip_epsilon=0.2)
    # ratio=exp(0)=1, min(1*1, clip(1,0.8,1.2)*1)=1, loss=-mean(1)=-1.
    assert float(loss) == -1.0
    assert abs(float(metrics["approx_kl"])) < 1e-6
    assert abs(float(metrics["ratio_mean"]) - 1.0) < 1e-6


def test_ppo_policy_loss_clip_frac_increases_with_divergence():
    adv = jnp.ones((100,))
    lp_old = jnp.zeros((100,))
    # log-prob difference of log(1.5) -> ratio ~1.5, outside [0.8, 1.2].
    lp_new = jnp.ones((100,)) * jnp.log(1.5)
    _, metrics = ppo_policy_loss(lp_new, lp_old, adv, clip_epsilon=0.2)
    assert float(metrics["clip_frac"]) == 1.0


def test_ppo_policy_loss_approx_kl_positive_for_divergent_policies():
    adv = jnp.ones((10,))
    lp_old = jnp.zeros((10,))
    lp_new = jnp.ones((10,)) * 0.5  # ratio = exp(0.5) ~ 1.649
    _, metrics = ppo_policy_loss(lp_new, lp_old, adv, clip_epsilon=0.2)
    # Schulman-2020 form: (r-1) - log(r) >= 0 always.
    assert float(metrics["approx_kl"]) > 0.0


# ---------------------------------------------------------------------------
# PPO value loss
# ---------------------------------------------------------------------------


def test_ppo_value_loss_clipping_picks_max_of_two_squared_errors():
    v_new = jnp.array([10.0])
    v_old = jnp.array([0.0])
    returns = jnp.array([5.0])
    loss = ppo_value_loss(v_new, v_old, returns, clip_epsilon=0.1)
    # v_clipped = 0 + clip(10-0, -0.1, 0.1) = 0.1
    # unclipped SE = (10-5)^2 = 25
    # clipped SE   = (0.1-5)^2 = 24.01
    # max = 25; 0.5 * max = 12.5
    assert abs(float(loss) - 12.5) < 1e-4


def test_ppo_value_loss_zero_on_perfect_fit():
    # Only zero when BOTH v_new and v_clipped match returns.
    # Simplest case: v_new == v_old == returns.
    v_new = jnp.array([5.0, -3.0, 0.0])
    v_old = v_new.copy()
    returns = v_new.copy()
    loss = ppo_value_loss(v_new, v_old, returns, clip_epsilon=0.2)
    assert abs(float(loss)) < 1e-6


# ---------------------------------------------------------------------------
# GAE
# ---------------------------------------------------------------------------


def test_compute_gae_no_terminal_gamma_lambda_one():
    T, B = 5, 2
    rewards = jnp.ones((T, B))
    values = jnp.zeros((T + 1, B))
    dones = jnp.zeros((T, B))
    trunc = jnp.zeros((T, B))
    adv, ret = compute_gae(rewards, values, dones, trunc, gamma=1.0, gae_lambda=1.0)
    # With V=0 and gamma=lambda=1, adv[t] = sum_{i=t}^{T-1} r_i = T - t.
    expected = jnp.array([[5, 5], [4, 4], [3, 3], [2, 2], [1, 1]], dtype=jnp.float32)
    assert bool(jnp.all(adv == expected))
    # returns = adv + V = adv (V is zero).
    assert bool(jnp.all(ret == expected))


def test_compute_gae_hard_terminal_blocks_future_propagation():
    """Hard termination at t=2 (done=1, truncation=0) must zero bootstrap past t=2."""
    T, B = 5, 1
    rewards = jnp.ones((T, B))
    values = jnp.zeros((T + 1, B))
    dones = jnp.array([[0], [0], [1], [0], [0]], dtype=jnp.float32)
    trunc = jnp.zeros((T, B))
    adv, _ = compute_gae(rewards, values, dones, trunc, gamma=1.0, gae_lambda=1.0)
    # Expected col 0 = [3, 2, 1, 2, 1]:
    #   t=2: gae = 1 + 0 - 0 = 1 (no future propagation).
    #   t=1: gae = 1 + 1*0 - 0 + 1*1*1*1 = 2.
    #   t=0: gae = 1 + 1*0 - 0 + 1*1*1*2 = 3.
    #   t=3, t=4: unaffected by t=2 terminal (nt=1 at those).
    assert adv[:, 0].tolist() == [3.0, 2.0, 1.0, 2.0, 1.0]


def test_compute_gae_truncation_preserves_bootstrap():
    """done=1 AND truncation=1 should keep bootstrap (time-limit truncation)."""
    T, B = 5, 1
    rewards = jnp.ones((T, B))
    # Non-zero values make the bootstrap observable.
    values = jnp.ones((T + 1, B)) * 0.5
    # Same termination pattern, but now marked as truncation.
    dones_trunc = jnp.array([[0], [0], [1], [0], [0]], dtype=jnp.float32)
    trunc = jnp.array([[0], [0], [1], [0], [0]], dtype=jnp.float32)
    adv_trunc, _ = compute_gae(
        rewards, values, dones_trunc, trunc, gamma=1.0, gae_lambda=1.0
    )

    # Hard terminal version for comparison.
    dones_hard = dones_trunc
    trunc_zero = jnp.zeros_like(trunc)
    adv_hard, _ = compute_gae(
        rewards, values, dones_hard, trunc_zero, gamma=1.0, gae_lambda=1.0
    )

    # Truncated advantage at the terminal step should be strictly larger
    # (value bootstrap is kept, unlike hard termination).
    assert float(adv_trunc[2, 0]) > float(adv_hard[2, 0])


def test_compute_gae_returns_equals_advantages_plus_values():
    T, B = 6, 3
    rewards = jax.random.normal(jax.random.PRNGKey(0), (T, B))
    values = jax.random.normal(jax.random.PRNGKey(1), (T + 1, B))
    dones = jnp.zeros((T, B))
    trunc = jnp.zeros((T, B))
    adv, ret = compute_gae(rewards, values, dones, trunc, gamma=0.99, gae_lambda=0.95)
    # returns == advantages + V_t, by definition.
    assert bool(jnp.allclose(ret, adv + values[:-1], atol=1e-5))


# ---------------------------------------------------------------------------
# Explained variance
# ---------------------------------------------------------------------------


def test_explained_variance_perfect_prediction():
    returns = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    values = returns.copy()
    assert abs(float(explained_variance(values, returns)) - 1.0) < 1e-6


def test_explained_variance_zero_prediction():
    # values = 0 -> residual = returns -> EV = 1 - Var(returns)/Var(returns) = 0.
    values = jnp.zeros(5)
    returns = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ev = explained_variance(values, returns)
    assert abs(float(ev)) < 1e-4
