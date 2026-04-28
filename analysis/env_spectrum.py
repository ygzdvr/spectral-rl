#!/usr/bin/env python3
"""Spectral analysis of controlled JaxGCRL environments.

ROADMAP §6 Phase 0 (revised). Computes the spectrum of an environment's
state-transition dynamics under two distinct conventions:

  1. **DMDc (Dynamic Mode Decomposition with Control)** — Proctor, Brunton,
     Kutz (2016, SIAM J. Appl. Dyn. Sys.). Models

         s_{t+1} ≈ A · s_t + B · a_t

     and returns the eigenvalues of A — the *autonomous* part of the
     dynamics. By factoring out the action's contribution explicitly, DMDc
     gives a spectrum that is much closer to a property of the environment
     itself rather than a property of (env × action distribution). DMDc is
     the principled choice for the **open-loop controlled spectrum**: when
     paired with random-action rollouts (--action-source random), DMDc
     extracts an autonomous-dynamics A whose spectrum is closer to a
     property of the env itself than the closed-loop M from plain DMD.
     With a trained policy, DMDc instead extracts the **closed-loop skill
     spectrum** (factoring out the action's *linear* effect; the policy's
     nonlinear contribution remains in the residual).

  2. **Closed-loop DMD** — plain DMD on s_{t+1} ≈ M · s_t. Convolves env
     physics with whatever action distribution drove the rollouts (random,
     ε-greedy, expert). Useful as a baseline / sanity-check, but the
     resulting spectrum changes if you change the policy. The original
     ROADMAP §6 Phase 0 method, kept here for comparison.

Both modes use Hankel time-delay embedding (state lag K) for the state. DMDc
additionally requires the driving action ``a_{t+K-1}`` per snapshot pair (the
single action that produced the new entry in the next-window); time-delay
embedding of actions is not used by default.

Outputs (per (env, mode, seed) call):
  - **DMD/DMDc eigenvalue spectrum** (complex λ_i sorted by |λ|), with
    continuous-time conversion freq_Hz = angle(λ) / (2π·dt),
    growth_rate = log|λ| / dt.
  - **2D spectral density** binned on (|λ|, freq_Hz) so spectra can be
    compared as densities (eigenvalues are unordered points; raw cosine sim
    on sorted-by-magnitude vectors is a poor metric).
  - **Power spectral density per observation dimension** (Welch), averaged
    across episode segments. Independent cross-check.
  - **Effective rank** of the snapshot matrix (participation ratio of σ_i).

H-spec1 stability test: with ``--validate-stability N`` we run N reseeds,
build the 2D spectral density per seed, and report mean/min cosine similarity
across the histogram-flattened densities. Threshold ≥ 0.85.

Usage (examples):
    # DMDc (default), 200 episodes, validate stability across 5 reseeds:
    python analysis/env_spectrum.py --env humanoid --backend spring \\
        --num-episodes 200 --K 32 --rank 64 --validate-stability 5

    # Plain closed-loop DMD for comparison:
    python analysis/env_spectrum.py --env humanoid --backend spring \\
        --mode closed_loop_dmd --num-episodes 200

Output: `data/env_spectra/{env}.npz`. ``env_name`` is saved as a 0-dim numpy
string array — use ``str(d['env_name'])`` to recover the Python str.

Conventions:
  - Snapshot pairs (X1, X2) and the corresponding action snapshot U are
    built strictly within episode segments — never across an auto-reset
    boundary, which would inject spurious modes.
  - Observations are z-scored per dimension before DMD/DMDc; this is a
    similarity transform on the linear part of the dynamics, so eigenvalues
    are preserved (modulo a constant offset that is absorbed into residual
    error for nonlinear systems).
  - Random actions ~ Uniform[-1, 1]^action_dim, matching tanh-squashed PPO.
  - For high-dim envs (humanoid: 271-dim, K=32 → 8672-dim columns), snapshot
    pairs are uniformly subsampled to ``--max-snapshots``.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal as sp_signal


# =============================================================================
# Rollout collection
# =============================================================================

def collect_random_rollouts(
    env_name: str,
    *,
    backend: Optional[str],
    num_episodes: int,
    episode_length: int,
    num_parallel: int,
    seed: int,
    env_kwargs: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Collect random-action rollouts and return obs + done + actions + dt.

    Uses brax's ``training.wrap`` (auto-reset on done) and steps for
    ``episode_length`` steps per batch with ``num_parallel`` independent envs.
    Auto-reset means obs[t+1] after done[t]=True is from a NEW episode — this
    is handled downstream by ``segment_episode``.

    Action recording convention: ``actions[t]`` is the action that was taken
    AT obs[t-1] producing obs[t]. ``actions[0]`` is a dummy zero (no action
    was taken before the initial state). This convention keeps actions
    aligned in length with obs, simplifying segment indexing for DMDc.

    Args:
        env_name: passed to ``stj.rl.env_bridge.create_env``.
        backend: optional brax backend override (default: env's preference).
        num_episodes: target number of episode rollouts (rounded UP via batches).
        episode_length: env.step calls per parallel-env trajectory.
        num_parallel: parallel envs per batch (use larger for throughput).
        seed: PRNG seed for reset + actions.
        env_kwargs: extra kwargs forwarded to env constructor (e.g.
            ``{"dense_reward": True}``).

    Returns:
        obs:     (n_episodes, episode_length, obs_dim) float32
        done:    (n_episodes, episode_length) bool — True at the LAST step
                 of each episode.
        actions: (n_episodes, episode_length, action_dim) float32 — driving
                 actions; actions[:, 0] is dummy zero.
        dt:      sampling period in seconds (one env.step).
    """
    # Lazy imports so the script is importable without jax/env deps.
    import jax
    import jax.numpy as jnp
    from stj.rl.env_bridge import create_env, wrap_for_training

    env_kwargs = env_kwargs or {}
    raw_env = create_env(env_name, backend=backend, **env_kwargs)
    env = wrap_for_training(raw_env, episode_length=episode_length, action_repeat=1)

    obs_dim = int(env.observation_size)
    action_size = int(env.action_size)
    # Brax exposes ``dt`` on both raw and wrapped envs; fall back if missing.
    dt = float(getattr(raw_env, "dt", 0.05))

    n_batches = math.ceil(num_episodes / num_parallel)

    # JIT-compile one rollout step. We sample the action OUTSIDE the jit so
    # we can capture it as part of the output trace; the env.step itself is
    # jitted for speed via the inner ``step_only_fn``.
    def step_fn(state, key):
        a = jax.random.uniform(
            key, (num_parallel, action_size), minval=-1.0, maxval=1.0
        )
        new_state = env.step(state, a)
        return new_state, (new_state.obs, new_state.done, a)

    step_fn_jit = jax.jit(step_fn)

    key = jax.random.PRNGKey(seed)
    obs_all, done_all, act_all = [], [], []

    for b in range(n_batches):
        key, b_key = jax.random.split(key)
        ep_keys = jax.random.split(b_key, num_parallel)
        state = env.reset(ep_keys)

        # T = episode_length entries. obs/done/actions all length T.
        # actions[0] is dummy zero (no action before initial state).
        obs_seq = [state.obs]
        done_seq = [jnp.zeros((num_parallel,), dtype=jnp.float32)]
        act_seq = [jnp.zeros((num_parallel, action_size), dtype=jnp.float32)]

        for t in range(episode_length - 1):
            key, sub = jax.random.split(key)
            state, (o, d, a) = step_fn_jit(state, sub)
            obs_seq.append(o)
            done_seq.append(d)
            act_seq.append(a)

        # Stack: (T, num_parallel, *) then transpose to (num_parallel, T, *).
        obs_batch = jnp.stack(obs_seq, axis=0).transpose(1, 0, 2)
        done_batch = jnp.stack(done_seq, axis=0).transpose(1, 0)
        act_batch = jnp.stack(act_seq, axis=0).transpose(1, 0, 2)

        obs_all.append(np.asarray(obs_batch, dtype=np.float32))
        done_all.append(np.asarray(done_batch) > 0.5)
        act_all.append(np.asarray(act_batch, dtype=np.float32))

    obs = np.concatenate(obs_all, axis=0)[:num_episodes]
    done = np.concatenate(done_all, axis=0)[:num_episodes]
    actions = np.concatenate(act_all, axis=0)[:num_episodes]
    return obs, done, actions, dt


# =============================================================================
# Policy-driven rollouts (for ρ_trained ≠ ρ_random decomposition)
# =============================================================================

def collect_policy_rollouts(
    env_name: str,
    *,
    config_path: str,
    checkpoint_path: str,
    num_episodes: int,
    episode_length: int,
    num_parallel: int,
    seed: int,
    deterministic: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Collect rollouts using a trained PPO policy.

    Loads ``stj.rl.PPOTrainer`` with the given config and checkpoint, runs
    ``num_parallel`` parallel deterministic (or stochastic) rollouts using
    the trained actor, and returns the same (obs, done, actions, dt) tuple
    as ``collect_random_rollouts`` for downstream DMD/DMDc.

    The trainer's ``running_stats`` are loaded from the checkpoint and used
    to z-score observations for the policy input — matching the policy's
    training distribution. Raw obs are recorded for spectral analysis.

    Args:
        env_name: must match the policy's training env.
        config_path: YAML the policy was trained with (e.g. the
            ``config.yaml`` saved alongside the checkpoint).
        checkpoint_path: orbax dir (e.g. ``runs/probes/.../best``).
        num_episodes, episode_length, num_parallel, seed: as in
            ``collect_random_rollouts``.
        deterministic: if True, action = mode of policy (tanh(mean) under
            tanh squash); if False, sample from the (tanh-squashed)
            Gaussian.

    Returns:
        obs, done, actions, dt — identical shape conventions to
        ``collect_random_rollouts`` (obs in original env scale; ``actions[0]``
        is dummy zero).
    """
    import jax
    import jax.numpy as jnp
    from stj.rl import PPOTrainer, RLTrainConfig
    from stj.rl.history import history_seed, history_step, init_history
    from stj.rl.normalizer import normalize

    overrides = [
        f"checkpoint.resume_from={checkpoint_path}",
        "wandb.enabled=false",
        f"data.num_envs={num_parallel}",
        f"data.episode_length={episode_length}",
        f"data.env_name={env_name}",
        f"seed={seed}",
    ]
    cfg = RLTrainConfig.load(config_path, overrides=overrides)
    trainer = PPOTrainer(cfg)

    # ----- VERIFICATION: was the checkpoint actually loaded? -----
    # PPOTrainer.__init__ calls _restore_checkpoint when cfg.checkpoint.resume_from
    # is set. The most reliable signal is loop_state.actor_step (and env_steps),
    # which start at 0 for a fresh trainer and are restored to the checkpoint's
    # values on successful load. If they're 0 here, the load silently failed.
    loaded_actor_step = int(trainer.loop_state.actor_step)
    loaded_env_steps = int(trainer.loop_state.env_steps)
    if loaded_actor_step == 0 and loaded_env_steps == 0:
        raise RuntimeError(
            f"Checkpoint at {checkpoint_path} appears NOT to have been loaded "
            f"(loop_state.actor_step=0, env_steps=0 after PPOTrainer init). "
            f"Spectra would reflect a randomly-initialized actor — refusing "
            f"to proceed. Verify the checkpoint path and config_path match a "
            f"completed training run."
        )
    print(
        f"  [policy-rollout] PPOTrainer loaded from {checkpoint_path}\n"
        f"                   actor_step={loaded_actor_step}, "
        f"env_steps={loaded_env_steps}"
    )

    # ----- Eval-return verification (Patch D) -----
    # actor_step > 0 confirms checkpoint *files* were loaded, but doesn't
    # confirm the policy is the right one (e.g., wrong env_name producing
    # garbage actions still passes the actor_step check). A quick eval
    # gives a return number the user can compare to known-good baselines.
    try:
        eval_metrics = trainer.evaluate()
        msg = (
            f"  [policy-rollout] eval verification: "
            f"return_iqm={float(eval_metrics['eval/return_iqm']):.2f}, "
            f"return_mean={float(eval_metrics['eval/return_mean']):.2f}, "
            f"ep_len={float(eval_metrics['eval/episode_length']):.1f}"
        )
        # Append env-specific success metrics if present.
        for k, v in sorted(eval_metrics.items()):
            if (k.startswith("eval/env_") and not k.endswith(("_steps",
                "_time_to_first", "_hit_rate"))):
                try:
                    msg += f", {k.replace('eval/env_', '')}={float(v):.3f}"
                except (TypeError, ValueError):
                    pass
        print(msg)
    except Exception as exc:
        print(f"  [policy-rollout] eval verification SKIPPED: {exc!r}")

    env = trainer.env
    actor_critic = trainer.actor_critic
    obs_dim = int(trainer.obs_dim)
    action_size = int(env.action_size)
    history_len = int(cfg.data.history_len)
    normalize_obs_flag = bool(cfg.data.normalize_obs)
    obs_clip = float(cfg.data.obs_clip)
    action_squash = bool(cfg.ppo.action_squash)
    # Find dt — try wrapped env then unwrapped, fall back to 0.05.
    raw_env = trainer.env
    while hasattr(raw_env, "env"):
        raw_env = raw_env.env
    dt = float(getattr(raw_env, "dt", 0.05))

    # JIT a single rollout step. Captures running_stats by closure (it's
    # frozen during inference; no updates).
    running_stats = trainer.running_stats

    # Pass the outer deterministic flag through to forward_all. ``forward_all``
    # may use it for things beyond action sampling (dropout, layernorm stats,
    # log_std parameterization). When sampling stochastically we want the
    # policy in train-eval mode that matches how the policy was *used* during
    # training rollouts, so deterministic=False at the call site too.
    fa_det = bool(deterministic)

    def step_fn(carry, key):
        env_state, history = carry
        mean, log_std, _v = actor_critic.forward_all(
            history.buffer, deterministic=fa_det
        )
        if deterministic:
            action = jnp.tanh(mean) if action_squash else mean
        else:
            std = jnp.exp(log_std)
            noise = jax.random.normal(key, mean.shape, dtype=mean.dtype)
            action_raw = mean + std * noise
            action = jnp.tanh(action_raw) if action_squash else action_raw
        new_state = env.step(env_state, action)
        new_obs_raw = new_state.obs
        if normalize_obs_flag:
            new_obs_n = normalize(running_stats, new_obs_raw, clip=obs_clip)
        else:
            new_obs_n = new_obs_raw
        new_history = history_step(history, new_obs_n, new_state.done)
        return (new_state, new_history), (new_state.obs, new_state.done, action)

    step_fn_jit = jax.jit(step_fn)

    n_batches = math.ceil(num_episodes / num_parallel)
    key = jax.random.PRNGKey(seed)
    obs_all, done_all, act_all = [], [], []

    for b in range(n_batches):
        key, b_key = jax.random.split(key)
        ep_keys = jax.random.split(b_key, num_parallel)
        env_state = env.reset(ep_keys)

        # Initial obs at t=0 + dummy action + non-done.
        initial_obs_raw = env_state.obs
        if normalize_obs_flag:
            initial_obs_n = normalize(
                running_stats, initial_obs_raw, clip=obs_clip
            )
        else:
            initial_obs_n = initial_obs_raw
        history = init_history(num_parallel, history_len, obs_dim)
        history = history_seed(history, initial_obs_n)

        obs_seq = [initial_obs_raw]
        done_seq = [jnp.zeros((num_parallel,), dtype=jnp.float32)]
        act_seq = [jnp.zeros((num_parallel, action_size), dtype=jnp.float32)]

        carry = (env_state, history)
        for _ in range(episode_length - 1):
            key, sub = jax.random.split(key)
            carry, (o, d, a) = step_fn_jit(carry, sub)
            obs_seq.append(o)
            done_seq.append(d)
            act_seq.append(a)

        obs_batch = jnp.stack(obs_seq, axis=0).transpose(1, 0, 2)
        done_batch = jnp.stack(done_seq, axis=0).transpose(1, 0)
        act_batch = jnp.stack(act_seq, axis=0).transpose(1, 0, 2)

        obs_all.append(np.asarray(obs_batch, dtype=np.float32))
        done_all.append(np.asarray(done_batch) > 0.5)
        act_all.append(np.asarray(act_batch, dtype=np.float32))

    obs = np.concatenate(obs_all, axis=0)[:num_episodes]
    done = np.concatenate(done_all, axis=0)[:num_episodes]
    actions = np.concatenate(act_all, axis=0)[:num_episodes]
    return obs, done, actions, dt


# =============================================================================
# Episode segmentation (respect auto-reset boundaries)
# =============================================================================

def segment_boundaries(done: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Return [(start, end_exclusive), ...] for each contiguous episode.

    A segment is everything between two consecutive ``done=True`` markers
    (inclusive of the closing done step). Trailing data with no closing done
    is also returned if it meets ``min_len``.

    Used by both ``segment_episode`` (state-only) and the DMDc snapshot
    builder, which needs to slice obs and actions with the same boundaries.
    """
    T = len(done)
    boundaries = []
    start = 0
    for t in range(T):
        if done[t]:
            if (t + 1 - start) >= min_len:
                boundaries.append((start, t + 1))
            start = t + 1
    if (T - start) >= min_len:
        boundaries.append((start, T))
    return boundaries


def segment_episode(
    obs: np.ndarray, done: np.ndarray, min_len: int
) -> list[np.ndarray]:
    """Cut a single rollout into per-episode segments at every done.

    Args:
        obs:  (T, obs_dim)
        done: (T,) bool — True at the LAST step of an episode.
        min_len: drop segments shorter than this (e.g., K+1 for Hankel).

    Returns:
        list of (segment_T, obs_dim) arrays, each a contiguous episode.
    """
    return [obs[s:e] for (s, e) in segment_boundaries(done, min_len)]


# =============================================================================
# Hankel time-delay embedding & snapshot pair construction
# =============================================================================

def episode_hankel_pairs(segment: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Build (X1, X2) pairs from a single contiguous episode segment.

    Time-delay embedding stacks K consecutive observations into one column:
        column at time t = [obs_t, obs_{t+1}, ..., obs_{t+K-1}].ravel()
    Then X1[:, i] = column at time i, X2[:, i] = column at time i+1.

    For a segment of length T, we get T - K snapshot pairs.

    Args:
        segment: (T, obs_dim)
        K: time-lag.

    Returns:
        X1, X2: (K * obs_dim, T - K)
    """
    T, obs_dim = segment.shape
    n_pairs = T - K
    if n_pairs <= 0:
        return np.zeros((K * obs_dim, 0)), np.zeros((K * obs_dim, 0))

    # Build (T - K + 1, K * obs_dim) matrix of stacked windows.
    # Loop is fast for typical K (<= 64) and gives explicit control over copying.
    flat = np.empty((T - K + 1, K * obs_dim), dtype=segment.dtype)
    for i in range(T - K + 1):
        flat[i] = segment[i : i + K].ravel()

    X1 = flat[:-1].T  # (K * obs_dim, T - K)
    X2 = flat[1:].T
    return X1, X2


def episode_action_snapshots_for_pairs(
    segment_actions: np.ndarray, K: int
) -> np.ndarray:
    """Extract the driving action per Hankel pair for a single segment.

    Convention: ``actions[t]`` is the action that produced obs[t] from obs[t-1].
    For a Hankel pair pair_i in this segment (X1 column = obs window starting
    at relative time i, X2 column = window starting at i+1), the action that
    drives the new entry obs[i+K] (the new last element of X2) is
    ``actions[i+K]`` in the segment-relative indexing.

    Args:
        segment_actions: (L, action_dim) — actions aligned with obs of same
            segment (length L; ``segment_actions[0]`` is the dummy zero
            from the rollout collector).
        K: Hankel time-lag.

    Returns:
        U: (action_dim, L - K) where U[:, pair_i] = segment_actions[K + pair_i].
    """
    L = segment_actions.shape[0]
    n_pairs = L - K
    if n_pairs <= 0:
        return np.zeros((segment_actions.shape[1], 0))
    # Action indices: K, K+1, ..., K + n_pairs - 1 = L - 1.
    return segment_actions[K : K + n_pairs].T


# Metadata keys that flow with snapshot pairs through the streaming sinks.
_STREAMING_META_KEYS = (
    "episode_id", "start_t", "end_t",
    "rollout_id", "segment_start_t", "segment_end_t",
)


def _new_streaming_sink(
    *, max_K: Optional[int], n_features: int,
    action_dim: Optional[int], dtype,
) -> dict:
    """Allocate a streaming sink. ``max_K=None`` → unbounded list-buffer
    (peak grows with input). ``max_K`` set → fixed-capacity reservoir
    (peak bounded by max_K columns)."""
    if max_K is None:
        return {
            "mode": "list",
            "X1": [], "X2": [], "U": [],
            "meta": {k: [] for k in _STREAMING_META_KEYS},
        }
    return {
        "mode": "reservoir", "max_K": int(max_K),
        "X1": np.empty((n_features, max_K), dtype=dtype),
        "X2": np.empty((n_features, max_K), dtype=dtype),
        "U": (np.empty((action_dim, max_K), dtype=dtype)
              if action_dim is not None else None),
        "meta": {k: np.empty(max_K, dtype=np.int32) for k in _STREAMING_META_KEYS},
        "filled": 0,
        "n_seen": 0,
    }


def _sink_add_batch(
    sink: dict, X1_seg: np.ndarray, X2_seg: np.ndarray,
    U_seg: Optional[np.ndarray], meta_seg: dict,
    rng: np.random.Generator,
) -> None:
    """Append a per-segment batch of columns into a streaming sink.

    ``"list"`` sinks just append references (no copy). ``"reservoir"`` sinks
    apply Vitter's Algorithm R column-by-column: fill phase first, then
    replacement phase with acceptance probability ``max_K / (n_seen + 1)``.
    """
    if sink["mode"] == "list":
        sink["X1"].append(X1_seg)
        sink["X2"].append(X2_seg)
        if U_seg is not None:
            sink["U"].append(U_seg)
        for k in _STREAMING_META_KEYS:
            sink["meta"][k].append(meta_seg[k])
        return

    # Reservoir.
    n_seg = X1_seg.shape[1]
    if n_seg == 0:
        return
    max_K = sink["max_K"]
    has_U = sink["U"] is not None
    j = 0

    # Phase 1: fill empty slots first (vectorized contiguous copy).
    if sink["filled"] < max_K:
        n_fill = min(max_K - sink["filled"], n_seg)
        end = sink["filled"] + n_fill
        sink["X1"][:, sink["filled"]:end] = X1_seg[:, :n_fill]
        sink["X2"][:, sink["filled"]:end] = X2_seg[:, :n_fill]
        if has_U:
            sink["U"][:, sink["filled"]:end] = U_seg[:, :n_fill]
        for k in _STREAMING_META_KEYS:
            sink["meta"][k][sink["filled"]:end] = meta_seg[k][:n_fill]
        sink["filled"] = end
        sink["n_seen"] += n_fill
        j = n_fill

    # Phase 2: replacement. Pre-draw all RNG samples for the remaining
    # columns at once, then loop over accepted ones (slot collisions: the
    # later one wins, which is the correct semantics for Algorithm R).
    if j < n_seg:
        n_rem = n_seg - j
        i_vals = np.arange(sink["n_seen"], sink["n_seen"] + n_rem)
        r_vals = rng.integers(0, i_vals + 1)  # vectorized RNG draw
        accept = r_vals < max_K
        accepted_local = np.where(accept)[0]  # indices into [0, n_rem)
        for k_loc in accepted_local:
            slot = int(r_vals[k_loc])
            src_j = j + int(k_loc)
            sink["X1"][:, slot] = X1_seg[:, src_j]
            sink["X2"][:, slot] = X2_seg[:, src_j]
            if has_U:
                sink["U"][:, slot] = U_seg[:, src_j]
            for mk in _STREAMING_META_KEYS:
                sink["meta"][mk][slot] = meta_seg[mk][src_j]
        sink["n_seen"] += n_rem


def _sink_finalize(
    sink: dict, has_U: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray],
           Optional[np.ndarray], Optional[dict]]:
    """Concat / trim a sink. Returns (X1, X2, U_or_None, meta_or_None)."""
    if sink["mode"] == "list":
        if not sink["X1"]:
            return None, None, None, None
        X1 = np.concatenate(sink["X1"], axis=1)
        X2 = np.concatenate(sink["X2"], axis=1)
        U = np.concatenate(sink["U"], axis=1) if has_U else None
        meta = {k: np.concatenate(sink["meta"][k])
                for k in _STREAMING_META_KEYS}
        return X1, X2, U, meta
    f = sink["filled"]
    if f == 0:
        return None, None, None, None
    return (
        sink["X1"][:, :f].copy(),
        sink["X2"][:, :f].copy(),
        sink["U"][:, :f].copy() if has_U else None,
        {k: sink["meta"][k][:f].copy() for k in _STREAMING_META_KEYS},
    )


def build_snapshot_pairs_streaming(
    obs: np.ndarray,
    done: np.ndarray,
    K: int,
    *,
    holdout_mode: str,
    holdout_frac: float,
    rng: np.random.Generator,
    actions: Optional[np.ndarray] = None,
    max_snapshots_train: Optional[int] = None,
    max_snapshots_test: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], dict,
           Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray],
           Optional[dict]]:
    """Episode-aware split + Hankel build with **per-bucket reservoir sampling**.

    Decides train/test assignment at the segment level, then walks segments
    and feeds per-segment Hankel batches into pre-split sinks. Each sink is
    one of:

      - **List buffer** (no cap): accumulates segment references; at
        finalization concatenates. Peak memory contribution ≈ total bucket.
      - **Reservoir** (capped at ``max_K``): pre-allocated `(n_features,
        max_K)` buffer; per-batch admission via Vitter's Algorithm R. Peak
        memory contribution ≈ ``max_K`` columns + one segment in flight.

    With ``max_snapshots_train`` and ``max_snapshots_test`` BOTH set, the
    overall peak is

        O( max_snapshots_train + max_snapshots_test + one_segment )

    independent of the total number of pairs. With ``max_snapshots_test=None``
    the test sink is a list buffer and contributes its full train+test size
    (so peak is ``max_snapshots_train + total_test + one_segment``).

    Supported holdout modes:
      - ``"episodes"``:           whole-segment train/test routing.
                                  Hard-fails on < 2 segments.
      - ``"contiguous_blocks"``:  within each segment, last ``holdout_frac``
                                  pairs go to test (rest to train).
      - ``"random_pairs"``:       NOT supported here. Use the standard path.

    Returns:
        (X1_train, X2_train, U_train, meta_train,
         X1_test,  X2_test,  U_test,  meta_test)
    """
    if holdout_mode not in ("episodes", "contiguous_blocks"):
        raise ValueError(
            f"build_snapshot_pairs_streaming: holdout_mode must be 'episodes' "
            f"or 'contiguous_blocks'; got {holdout_mode!r}."
        )

    n_eps, T, obs_dim = obs.shape
    n_features = K * obs_dim
    has_U = actions is not None
    action_dim = int(actions.shape[2]) if has_U else None
    dtype = obs.dtype

    # ---- Pass 1: enumerate segments + segment-level assignment. ----
    segments = []  # list of (rollout_e, seg_start, seg_end, n_pairs_seg)
    for e in range(n_eps):
        for s, end in segment_boundaries(done[e], min_len=K + 1):
            n_pairs_seg = (end - s) - K
            if n_pairs_seg > 0:
                segments.append((e, s, end, n_pairs_seg))

    n_segs = len(segments)
    if n_segs == 0:
        raise ValueError(f"No snapshot pairs formed (smallest segment ≤ K={K}).")

    if holdout_mode == "episodes":
        if n_segs < 2:
            raise ValueError(
                f"holdout_mode='episodes' requires ≥ 2 segments; got {n_segs}."
            )
        n_test_segs = max(1, int(np.ceil(holdout_frac * n_segs)))
        n_test_segs = min(n_test_segs, n_segs - 1)
        seg_perm = rng.permutation(n_segs)
        test_seg_set = set(int(i) for i in seg_perm[:n_test_segs])
    else:
        test_seg_set = None

    # ---- Allocate sinks. ----
    train_sink = _new_streaming_sink(
        max_K=max_snapshots_train, n_features=n_features,
        action_dim=action_dim, dtype=dtype,
    )
    test_sink = _new_streaming_sink(
        max_K=max_snapshots_test, n_features=n_features,
        action_dim=action_dim, dtype=dtype,
    )

    # ---- Pass 2: walk segments, route to sinks. ----
    for seg_idx, (e, s, end, n_pairs_seg) in enumerate(segments):
        obs_seg = obs[e, s:end]
        X1_seg, X2_seg = episode_hankel_pairs(obs_seg, K)
        if has_U:
            act_seg = actions[e, s:end]
            U_seg = episode_action_snapshots_for_pairs(act_seg, K)
            assert U_seg.shape[1] == n_pairs_seg
        else:
            U_seg = None

        ep_id = np.full(n_pairs_seg, seg_idx, dtype=np.int32)
        start_t = (s + np.arange(n_pairs_seg, dtype=np.int32))
        end_t = start_t + np.int32(K)
        rollout_id = np.full(n_pairs_seg, e, dtype=np.int32)
        seg_start = np.full(n_pairs_seg, s, dtype=np.int32)
        seg_end = np.full(n_pairs_seg, end, dtype=np.int32)
        meta_seg = dict(
            episode_id=ep_id, start_t=start_t, end_t=end_t,
            rollout_id=rollout_id,
            segment_start_t=seg_start, segment_end_t=seg_end,
        )

        if holdout_mode == "episodes":
            target = test_sink if seg_idx in test_seg_set else train_sink
            _sink_add_batch(target, X1_seg, X2_seg, U_seg, meta_seg, rng)
        else:  # contiguous_blocks
            n_test_pairs = int(round(holdout_frac * n_pairs_seg))
            if n_test_pairs <= 0:
                _sink_add_batch(train_sink, X1_seg, X2_seg, U_seg, meta_seg, rng)
            else:
                cut = n_pairs_seg - n_test_pairs
                m_tr = {k: meta_seg[k][:cut] for k in _STREAMING_META_KEYS}
                m_te = {k: meta_seg[k][cut:] for k in _STREAMING_META_KEYS}
                _sink_add_batch(
                    train_sink, X1_seg[:, :cut], X2_seg[:, :cut],
                    U_seg[:, :cut] if has_U else None, m_tr, rng,
                )
                _sink_add_batch(
                    test_sink, X1_seg[:, cut:], X2_seg[:, cut:],
                    U_seg[:, cut:] if has_U else None, m_te, rng,
                )

        # Free the per-segment refs eagerly.
        del X1_seg, X2_seg, U_seg, meta_seg

    X1_train, X2_train, U_train, meta_train_arr = _sink_finalize(train_sink, has_U)
    X1_test, X2_test, U_test, meta_test_arr = _sink_finalize(test_sink, has_U)

    if X1_train is None:
        raise ValueError("Streaming split produced empty TRAIN bucket.")

    return (X1_train, X2_train, U_train, meta_train_arr,
            X1_test, X2_test, U_test, meta_test_arr)


def build_snapshot_pairs(
    obs: np.ndarray,
    done: np.ndarray,
    K: int,
    *,
    max_snapshots: Optional[int],
    rng: np.random.Generator,
    actions: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], dict]:
    """Aggregate Hankel snapshot pairs across all episodes + metadata.

    Episode boundaries are strictly respected: pairs only formed within a
    single contiguous episode segment.

    If ``actions`` is provided, also build the action snapshot matrix U for
    DMDc. ``actions`` must be aligned in shape with ``obs`` (per-step action
    record from ``collect_random_rollouts``).

    Per-pair metadata (preserved through subsampling) tracks provenance:
      - ``episode_id``:      GLOBAL id assigned to each contiguous segment
                             between done-resets. Different rollout-row +
                             post-reset segments get different ids.
      - ``rollout_id``:      which parallel-rollout row this pair came from
                             (i.e., the ``e`` index in obs[e, :, :]).
      - ``segment_start_t``: rollout-relative time at which the *segment*
                             this pair belongs to begins (constant within
                             a segment).
      - ``segment_end_t``:   rollout-relative time the segment ends
                             (exclusive; constant within a segment).
      - ``start_t``:         rollout-relative time of the first obs in
                             X1's window (varies pair-by-pair).
      - ``end_t``:           rollout-relative time of the last obs in
                             X2's window. ``end_t = start_t + K``.

    Args:
        obs:  (n_eps, T, obs_dim)
        done: (n_eps, T) bool
        K: Hankel time-lag.
        max_snapshots: cap on number of pairs (random subsample if exceeded).
        rng: numpy Generator for subsampling.
        actions: optional (n_eps, T, action_dim) — for DMDc.

    Returns:
        X1, X2: (K * obs_dim, n_pairs) with n_pairs ≤ max_snapshots.
        U:      (action_dim, n_pairs) if ``actions`` provided else None.
        metadata: dict with ``episode_id``, ``start_t``, ``end_t``, each
                  shape (n_pairs,) int32. Aligned with X1/X2/U.

    Raises:
        ValueError if no segment is long enough to form even one pair.
    """
    n_eps, T, obs_dim = obs.shape
    X1_list, X2_list, U_list = [], [], []
    ep_id_list, start_t_list, end_t_list = [], [], []
    rollout_id_list, seg_start_list, seg_end_list = [], [], []
    total_pairs = 0
    global_ep_counter = 0

    for e in range(n_eps):
        for s, end in segment_boundaries(done[e], min_len=K + 1):
            obs_seg = obs[e, s:end]
            X1_seg, X2_seg = episode_hankel_pairs(obs_seg, K)
            n_pairs_seg = X1_seg.shape[1]
            if n_pairs_seg <= 0:
                continue
            X1_list.append(X1_seg)
            X2_list.append(X2_seg)
            if actions is not None:
                act_seg = actions[e, s:end]
                U_seg = episode_action_snapshots_for_pairs(act_seg, K)
                assert U_seg.shape[1] == n_pairs_seg, (
                    f"Hankel/action snapshot misalignment: "
                    f"X1 has {n_pairs_seg} cols, U has {U_seg.shape[1]}"
                )
                U_list.append(U_seg)
            # Per-pair: episode_id (unique per segment) + start_t/end_t.
            ep_id_list.append(
                np.full(n_pairs_seg, global_ep_counter, dtype=np.int32)
            )
            start_t_arr = (s + np.arange(n_pairs_seg)).astype(np.int32)
            start_t_list.append(start_t_arr)
            end_t_list.append(start_t_arr + np.int32(K))
            # Per-segment-constant: rollout_id + segment bounds.
            rollout_id_list.append(np.full(n_pairs_seg, e, dtype=np.int32))
            seg_start_list.append(np.full(n_pairs_seg, s, dtype=np.int32))
            seg_end_list.append(np.full(n_pairs_seg, end, dtype=np.int32))
            total_pairs += n_pairs_seg
            global_ep_counter += 1

    if total_pairs == 0:
        raise ValueError(
            f"No snapshot pairs formed: smallest episode segment length must "
            f"exceed K={K}. Either reduce --K or use longer episodes."
        )

    X1 = np.concatenate(X1_list, axis=1)
    X2 = np.concatenate(X2_list, axis=1)
    U = np.concatenate(U_list, axis=1) if actions is not None else None
    metadata = {
        "episode_id": np.concatenate(ep_id_list),
        "start_t": np.concatenate(start_t_list),
        "end_t": np.concatenate(end_t_list),
        "rollout_id": np.concatenate(rollout_id_list),
        "segment_start_t": np.concatenate(seg_start_list),
        "segment_end_t": np.concatenate(seg_end_list),
    }

    if max_snapshots is not None and X1.shape[1] > max_snapshots:
        idx = rng.choice(X1.shape[1], size=max_snapshots, replace=False)
        idx.sort()  # cache-friendly locality
        X1 = X1[:, idx]
        X2 = X2[:, idx]
        if U is not None:
            U = U[:, idx]
        # Subsample metadata in lockstep — critical for episode-split holdout.
        metadata = {k: v[idx] for k, v in metadata.items()}

    return X1, X2, U, metadata


# =============================================================================
# Truncated SVD (use randomized for large matrices)
# =============================================================================

def randomized_svd(
    M: np.ndarray, *, n_components: int, n_iter: int = 5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp (2011) randomized SVD.

    Approximates the top-``n_components`` singular triplets of ``M`` in
    O(m·n·n_components) time via random projection + power iteration. Used
    when full SVD would be infeasible (very large m or n).

    Args:
        M: (m, n) dense matrix.
        n_components: desired truncation rank.
        n_iter: number of power iterations (more = sharper subspace, slower).
        seed: PRNG seed for the Gaussian projection.

    Returns:
        U: (m, n_components), s: (n_components,), Vh: (n_components, n).
    """
    m, n = M.shape
    k = min(n_components, m, n)
    rng = np.random.default_rng(seed)

    # Random Gaussian projection of the column space.
    Omega = rng.standard_normal((n, k + 10))  # +10 oversampling
    Y = M @ Omega  # (m, k+10)

    # Power iteration sharpens the subspace.
    for _ in range(n_iter):
        Y = M @ (M.T @ Y)

    # Orthonormal basis Q ∈ R^{m × (k+10)} for col-space of Y.
    Q, _ = np.linalg.qr(Y)
    # Project M into the smaller subspace.
    B = Q.T @ M  # (k+10, n)
    Ub, s, Vh = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    # Trim oversampled components.
    return U[:, :k], s[:k], Vh[:k]


def truncated_svd(
    M: np.ndarray, *, rank: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-``rank`` SVD; uses full numpy SVD for small matrices, randomized
    SVD otherwise. Threshold chosen so that full SVD memory + time is bounded
    (roughly ≤ 1 GB workspace, ≤ 60 s on CPU)."""
    m, n = M.shape
    use_randomized = (min(m, n) > 1000) or (m * n > 5e8)
    if use_randomized:
        return randomized_svd(M, n_components=rank, seed=seed)
    U, s, Vh = np.linalg.svd(M, full_matrices=False)
    r = min(rank, len(s))
    return U[:, :r], s[:r], Vh[:r, :]


# =============================================================================
# DMD: spectral analysis of state-transition operator
# =============================================================================

def compute_dmd(
    X1: np.ndarray, X2: np.ndarray, *, rank: int, seed: int = 0
) -> dict:
    """Exact DMD per Tu et al. 2014, Algorithm 1.

    Given snapshot pairs X2 ≈ A · X1 (column-wise), compute the rank-r
    eigendecomposition of A without materializing A itself.

    Steps:
        1. SVD of X1: X1 = U Σ V*
        2. Truncate to rank r: U_r, Σ_r, V_r
        3. Project A onto U_r-basis: Ã = U_r* X2 V_r Σ_r^{-1}  (r × r)
        4. Eigendecomp: Ã W = W Λ
        5. DMD eigenvalues are diag(Λ); equivalent to leading r eigenvalues
           of the full operator A under the rank-r assumption.

    The eigenvalues are sorted by |λ| descending so leading modes come first.

    Args:
        X1, X2: (n_features, n_snapshots) snapshot matrices.
        rank: SVD truncation rank.
        seed: passed to randomized SVD if used.

    Returns:
        Dict with:
          eigenvalues:     complex (rank,)  — DMD eigenvalues, sorted by |λ|
          singular_values: real    (rank,)  — top-r singular values of X1
    """
    # Cast to float64 for SVD stability — DMD eigenvalues can be tiny.
    X1 = np.ascontiguousarray(X1, dtype=np.float64)
    X2 = np.ascontiguousarray(X2, dtype=np.float64)

    # Step 1-2: truncated SVD of X1.
    U, s, Vh = truncated_svd(X1, rank=rank, seed=seed)
    if len(s) == 0:
        raise RuntimeError("SVD returned empty — X1 must be ill-formed.")

    # SAFETY: drop near-zero singular values. Without this, dividing by
    # near-zero singulars below sends Ã entries to ±∞ and the eigendecomp
    # returns garbage. Standard DMD threshold: 1e-10 × s_max (cf. Tu 2014).
    threshold = 1e-10 * s[0]
    keep = s > threshold
    if not keep.all():
        n_dropped = int((~keep).sum())
        print(f"  [compute_dmd] dropping {n_dropped}/{len(s)} near-zero "
              f"singular values (threshold {threshold:.2e})")
        U = U[:, keep]
        s = s[keep]
        Vh = Vh[keep, :]
    r = len(s)
    if r == 0:
        raise RuntimeError(
            "All singular values were below numerical threshold. X1 is "
            "essentially zero — check obs collection."
        )

    # Step 3: build Ã = U^T X2 V Σ^{-1}.  V = Vh.T (real, no conj needed).
    V = Vh.T
    # Order matters for memory: do U^T @ X2 first (gives r × n, smaller than n × r).
    X2V = X2 @ V                              # (n, r)
    X2VSinv = X2V * (1.0 / s)[None, :]        # (n, r) — X2 V Σ^{-1}
    A_tilde = U.T @ X2VSinv                    # (r, r)

    # Step 4-5: eigendecomp of the r × r reduced operator.
    eigvals, W = np.linalg.eig(A_tilde)        # W: (r, r) right eigenvectors

    # Sort by |λ| descending — leading modes first.
    sort_idx = np.argsort(-np.abs(eigvals))
    eigvals = eigvals[sort_idx]
    W = W[:, sort_idx]

    # ----- Exact DMD modes Φ = X2 V Σ^{-1} W (Tu 2014, Algorithm 2) -----
    # Each column of Φ is a spatial mode in the n-dim observable space.
    modes = X2VSinv @ W                        # (n, r) — complex DMD modes

    # ----- Mode amplitudes b: solve Φ b ≈ X1[:, 0] in least squares -----
    x0 = X1[:, 0].astype(np.complex128)
    b_amplitudes, *_ = np.linalg.lstsq(modes, x0, rcond=None)

    # ----- Modal coordinate time series Z = Φ⁺ X1, shape (r, m) -----
    # Each row z_i(t) is the projected coefficient of mode i onto X1 at
    # snapshot t. This is the natural time series for SAE-style alignment
    # against neuron activations (we save it in complex128; downstream may
    # take real or |z| depending on use). Note: at the snapshot level, not
    # the raw-obs level — Hankel windows are the snapshot unit.
    mode_timeseries, *_ = np.linalg.lstsq(
        modes, X1.astype(np.complex128), rcond=None
    )

    # ----- Per-mode "energy" over the snapshot window -----
    # Mode i contributes z_i(t) = b_i λ_i^t to the data. Total energy ≈
    # |b_i|² Σ_{t=0..T-1} |λ_i|^{2t}, which is a closed form for stable
    # modes. We use mode-NORM × |b| as a robust proxy that doesn't blow up
    # for marginally-unstable finite-data eigenvalues:
    #   energy_i = ||Φ_i||_2 · |b_i|
    # Higher = more dominant in the data. Use these to weight phase
    # selection in dmd_stu_init.select_dmd_phases(rank_by="energy").
    mode_norms = np.linalg.norm(modes, axis=0).astype(np.float64)  # (r,)
    mode_amps_abs = np.abs(b_amplitudes).astype(np.float64)         # (r,)
    mode_energy = mode_norms * mode_amps_abs                         # (r,)

    # ----- Reconstruction residual -----
    # Reduced-form check: ||Ã (U^T X1) - U^T X2||_F / ||U^T X2||_F.
    UX1 = U.T @ X1                              # (r, m)
    UX2 = U.T @ X2                              # (r, m)
    pred = A_tilde @ UX1                        # (r, m)
    residual = float(
        np.linalg.norm(UX2 - pred) / max(np.linalg.norm(UX2), 1e-12)
    )

    return {
        "eigenvalues": eigvals.astype(np.complex128),
        "singular_values": s,
        "modes": modes.astype(np.complex128),                  # (n, r)
        "mode_amplitudes": b_amplitudes.astype(np.complex128),  # (r,)
        "mode_energy": mode_energy,                              # (r,)
        "mode_timeseries": mode_timeseries.astype(np.complex128),  # (r, m)
        "residual": np.float64(residual),
        "Uhat": U,                                                # (n, r) state basis
        "A_tilde": A_tilde,                                       # (r, r) reduced
    }


# =============================================================================
# DMDc: Dynamic Mode Decomposition with Control (Proctor, Brunton, Kutz 2016)
# =============================================================================

def compute_dmdc(
    X: np.ndarray,
    X_prime: np.ndarray,
    U: np.ndarray,
    *,
    rank: int,
    seed: int = 0,
    action_scale_alpha: float = 1.0,
    include_bias: bool = False,
) -> dict:
    """DMDc — eigenvalues of the autonomous-dynamics operator A in

        s_{t+1} ≈ A · s_t + B · u_t   [+ c if include_bias]

    Two relative-scale knobs that affect the SVD of Ω = [X; αU(; 1)]:
      * action_scale_alpha: multiplies U so the relative weight of state
        and action variances in the SVD is tunable. Default 1.0 (no
        rescaling). Useful when raw action scale is much smaller or larger
        than (z-scored) state magnitudes.
      * include_bias: append a row of ones to Ω so the model becomes
        s_{t+1} ≈ A s_t + B u_t + c. The intercept c is extracted but
        not eigendecomposed (only A is). Default False — the recommended
        path is to z-score states and actions upstream, which makes c ≈ 0.

    By factoring out the action's contribution explicitly, the eigenvalues of
    A are much closer to a property of the environment itself rather than of
    (env × action distribution). Reference: Proctor, Brunton, Kutz, "Dynamic
    Mode Decomposition with Control", SIAM J. Appl. Dyn. Sys. 15(1), 2016.

    Algorithm (exact DMDc):
        1. Form Ω = [X; U] of shape (n + q, m).
        2. Truncated SVD: Ω = Ũ Σ̃ Ṽ*  (rank p̃, slightly larger than `rank`
           to capture both state and control modes).
        3. Truncated SVD of X': X' = Û Σ̂ V̂*  (rank r ≤ `rank`).
        4. Split Ũ into Ũ_1 (top n rows; state) and Ũ_2 (bottom q rows; ctrl).
        5. Reduced operators:
              Ã_r = Û.T  X'  Ṽ  Σ̃^{-1}  Ũ_1.T  Û     (r × r)
              B̃_r = Û.T  X'  Ṽ  Σ̃^{-1}  Ũ_2.T          (r × q)
           computed in memory-efficient order to avoid materializing the
           full (n × n) A matrix at any step.
        6. Eigendecomp of Ã_r — these are the leading r eigenvalues of A
           in the column space spanned by the top r left singular vectors
           of X'.

    Args:
        X, X_prime: (n, m) state snapshot pairs (X' = next-step states).
        U: (q, m) control snapshots (action driving each X→X' transition).
        rank: target SVD truncation rank for the reduced state space.
        seed: passed to randomized SVD.

    Returns:
        Dict with:
          eigenvalues:           complex (≤ rank,) — eigenvalues of Ã_r,
                                 sorted by |λ| descending.
          singular_values_omega: real (≤ p_target,) — SVD spectrum of [X; U].
          singular_values_Xprime: real (≤ rank,) — SVD spectrum of X'.
          B_reduced:             (r, q) — reduced control-influence matrix.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    X_prime = np.ascontiguousarray(X_prime, dtype=np.float64)
    U_in = np.ascontiguousarray(U, dtype=np.float64)

    n, m = X.shape
    q = U_in.shape[0]
    if X_prime.shape != X.shape:
        raise ValueError(
            f"X' shape {X_prime.shape} != X shape {X.shape}"
        )
    if U_in.shape[1] != m:
        raise ValueError(
            f"U has {U_in.shape[1]} cols, expected {m} to match X"
        )

    # Apply action-scale alpha (default 1.0 = no change).
    U = U_in * float(action_scale_alpha)

    # Step 1: form augmented matrix Ω = [X; U(; 1)] of shape (n + q [+1], m).
    if include_bias:
        ones = np.ones((1, m), dtype=np.float64)
        Omega = np.vstack([X, U, ones])
        q_aug = q + 1
    else:
        Omega = np.vstack([X, U])
        q_aug = q

    # Step 2: truncated SVD of Ω. Use slightly larger rank than `rank` to
    # ensure we capture both the state-space and control-space variance
    # adequately. Heuristic: rank + q + buffer.
    p_max = min(n + q, m)
    p_target = min(rank + q + 5, p_max)
    Utilde, stilde, Vhtilde = truncated_svd(Omega, rank=p_target, seed=seed)
    threshold_omega = 1e-10 * stilde[0]
    keep_omega = stilde > threshold_omega
    if not keep_omega.all():
        n_dropped = int((~keep_omega).sum())
        print(f"  [compute_dmdc] dropping {n_dropped}/{len(stilde)} "
              f"near-zero SVs of Ω (threshold {threshold_omega:.2e})")
        Utilde = Utilde[:, keep_omega]
        stilde = stilde[keep_omega]
        Vhtilde = Vhtilde[keep_omega, :]
    p_actual = len(stilde)

    # Step 3: truncated SVD of X' for the output (state-space) projection.
    Uhat, shat, _ = truncated_svd(X_prime, rank=rank, seed=seed)
    threshold_xp = 1e-10 * shat[0]
    keep_xp = shat > threshold_xp
    if not keep_xp.all():
        n_dropped = int((~keep_xp).sum())
        print(f"  [compute_dmdc] dropping {n_dropped}/{len(shat)} "
              f"near-zero SVs of X' (threshold {threshold_xp:.2e})")
        Uhat = Uhat[:, keep_xp]
        shat = shat[keep_xp]
    r_actual = len(shat)

    if p_actual == 0 or r_actual == 0:
        raise RuntimeError(
            "DMDc input is degenerate (all singular values dropped). "
            "Check that obs and actions vary across snapshots."
        )

    # Step 4: split Ũ into state (top n) and control+bias (bottom q_aug).
    U1 = Utilde[:n, :]    # (n, p_actual) — state component of Ω basis
    U2 = Utilde[n:, :]    # (q_aug, p_actual) — control (+ bias) basis

    # Step 5: reduced operators in memory-efficient order.
    # We avoid materializing the full A matrix (size n × n which can be
    # huge for Hankel-embedded high-dim envs).
    UhX = Uhat.T @ X_prime               # (r_actual, m)
    UhXV = UhX @ Vhtilde.T               # (r_actual, p_actual)
    piece_left = UhXV * (1.0 / stilde)[None, :]  # column-scale by Σ̃^{-1}
    piece_right_A = U1.T @ Uhat          # (p_actual, r_actual)
    A_tilde = piece_left @ piece_right_A # (r_actual, r_actual)
    B_tilde = piece_left @ U2.T          # (r_actual, q)

    # Step 6: eigendecomp of Ã_r → DMDc eigenvalues of A.
    eigvals, W = np.linalg.eig(A_tilde)
    sort_idx = np.argsort(-np.abs(eigvals))
    eigvals = eigvals[sort_idx]
    W = W[:, sort_idx]

    # ----- DMDc spatial modes (in original n-dim observable space) -----
    # Standard exact-DMDc mode formula projected back through Û:
    #   Φ = Û · W   (since Ã_r operates in the Û subspace)
    # This is the projected-DMD form. Exact DMDc would use
    # Φ_exact = X' Ṽ Σ̃^{-1} Ũ_1.T Û · W, but for our use (phase ranking)
    # the projected form is sufficient and much cheaper.
    modes = (Uhat @ W).astype(np.complex128)   # (n, r_actual)

    # ----- Mode amplitudes from initial condition: b = lstsq(Φ, X[:, 0]) -----
    x0 = X[:, 0].astype(np.complex128)
    b_amplitudes, *_ = np.linalg.lstsq(modes, x0, rcond=None)

    # ----- Modal coordinate time series Z = Φ⁺ X (r, m) -----
    mode_timeseries, *_ = np.linalg.lstsq(
        modes, X.astype(np.complex128), rcond=None
    )

    # ----- Per-mode energy proxy = ||Φ_i||_2 · |b_i| -----
    # Robust to marginally-unstable |λ| > 1 from finite-data DMD.
    mode_norms = np.linalg.norm(modes, axis=0).astype(np.float64)
    mode_amps_abs = np.abs(b_amplitudes).astype(np.float64)
    mode_energy = mode_norms * mode_amps_abs

    # ----- DIAGNOSTICS for ill-conditioning -----
    # When the action distribution is determined by the state (e.g.,
    # deterministic policy a = π(s)), the rows of U are a function of the
    # rows of X, and Ω = [X; U] is rank-deficient. DMDc then has freedom
    # to split the dynamics arbitrarily between A and B; the recovered A
    # eigenvalues become unreliable.
    #
    # Two diagnostics:
    #   - cond(Ω) ≈ stilde[0] / stilde[-1]: very large = ill-conditioned.
    #   - Reduced-form residual: ||X' - A_full X - B_full U||_F / ||X'||_F.
    #     We compute it in the reduced (r-dim) basis to avoid materializing
    #     full A and B (which can be n × n and n × q where n is huge).
    cond_omega = float(stilde[0] / max(stilde[-1], 1e-12))
    # Residual in reduced basis. With bias term, the prediction is
    # Ã_r·(Ûᵀ X) + B̃_r·[U; 1]. We need the same augmented input row for
    # the residual to be self-consistent.
    UhX_reduced = Uhat.T @ X         # (r, m)
    UhXp_reduced = Uhat.T @ X_prime  # (r, m)
    if include_bias:
        U_full = np.vstack([U, np.ones((1, m), dtype=np.float64)])
    else:
        U_full = U
    pred = A_tilde @ UhX_reduced + B_tilde @ U_full   # (r, m)
    residual = float(
        np.linalg.norm(UhXp_reduced - pred)
        / max(np.linalg.norm(UhXp_reduced), 1e-12)
    )

    # Split B_tilde into action and bias parts (if applicable).
    if include_bias:
        B_action = B_tilde[:, :q]      # (r, q)
        c_reduced = B_tilde[:, q:q + 1]  # (r, 1) — reduced intercept
    else:
        B_action = B_tilde
        c_reduced = None

    return {
        "eigenvalues": eigvals.astype(np.complex128),
        "singular_values_omega": stilde,
        "singular_values_Xprime": shat,
        "B_reduced": B_action,                  # (r, q)
        "c_reduced": c_reduced,                  # (r, 1) or None
        "modes": modes,                          # (n, r) complex
        "mode_amplitudes": b_amplitudes.astype(np.complex128),  # (r,)
        "mode_energy": mode_energy,              # (r,) float
        "mode_timeseries": mode_timeseries.astype(np.complex128),  # (r, m)
        "cond_omega": np.float64(cond_omega),
        "dmdc_residual": np.float64(residual),
        "action_scale_alpha": np.float64(action_scale_alpha),
        "include_bias": np.bool_(include_bias),
        "Uhat": Uhat,                            # (n, r) state basis (real)
        "A_tilde": A_tilde,                      # (r, r) reduced
    }


# =============================================================================
# Spectral density on (|λ|, ω) — proper density-based comparison of spectra
# =============================================================================

def compute_spectral_density_2d(
    eigenvalues: np.ndarray,
    *,
    dt: float,
    n_r: int = 20,
    n_omega: int = 40,
    r_max: float = 1.2,
    weights: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin DMD/DMDc eigenvalues into a 2D histogram on (|λ|, freq_Hz).

    Eigenvalues are *unordered* points in the complex plane. Comparing two
    spectra by sorting eigenvalues by |λ| and taking element-wise distance is
    statistically wrong. The right object is the spectral density:

        ρ(r, ω) = Σ_i a_i δ_(|λ_i|, arg(λ_i)/(2π·dt))

    Discretizing this density on an (|λ|, freq_Hz) grid and comparing
    histograms (e.g., by cosine similarity or Wasserstein) is a principled
    distance between spectra.

    Args:
        eigenvalues: complex array of DMD eigenvalues.
        dt: env timestep (for converting discrete-time arg(λ) to Hz).
        n_r: number of |λ| bins in [0, r_max].
        n_omega: number of frequency bins in [-fs/2, fs/2] (Nyquist range).
        r_max: maximum |λ| for binning (slightly > 1 to capture unstable
            modes from finite-data DMD).
        weights: optional per-eigenvalue weights (mode energies). Default
            uniform.

    Returns:
        density: (n_r, n_omega) float64, normalized so it sums to 1.
        r_edges: (n_r + 1,) edges of |λ| bins.
        omega_edges: (n_omega + 1,) edges of frequency bins, in Hz.
    """
    r = np.abs(eigenvalues)
    omega = np.angle(eigenvalues) / (2.0 * np.pi * dt)  # Hz
    fs_nyquist = 0.5 / dt
    if weights is None:
        weights = np.ones_like(r, dtype=np.float64)
    H, r_edges, omega_edges = np.histogram2d(
        r,
        omega,
        bins=[n_r, n_omega],
        range=[[0.0, r_max], [-fs_nyquist, fs_nyquist]],
        weights=weights.astype(np.float64),
    )
    s = H.sum()
    if s > 0:
        H = H / s
    return H.astype(np.float64), r_edges, omega_edges


def spectral_density_distance(
    d1: np.ndarray, d2: np.ndarray, metric: str = "cosine"
) -> float:
    """Distance between two 2D spectral densities (flattened histograms).

    metric:
      - "cosine": 1 - cosine_sim, in [0, 2]. Lower is more similar.
      - "cosine_sim": cosine_sim itself, in [-1, 1] (typically [0, 1] for
        non-negative densities). Higher is more similar — use this for
        H-spec1 reporting.
      - "l2": L2 norm of difference (Frobenius on flattened).
    """
    f1 = np.asarray(d1, dtype=np.float64).ravel()
    f2 = np.asarray(d2, dtype=np.float64).ravel()
    if metric == "l2":
        return float(np.linalg.norm(f1 - f2))
    n1 = np.linalg.norm(f1)
    n2 = np.linalg.norm(f2)
    if n1 < 1e-12 or n2 < 1e-12:
        if metric == "cosine":
            return 1.0
        if metric == "cosine_sim":
            return 0.0
    sim = float(np.dot(f1, f2) / (n1 * n2))
    if metric == "cosine":
        return 1.0 - sim
    if metric == "cosine_sim":
        return sim
    raise ValueError(f"Unknown metric: {metric!r}")


# =============================================================================
# Power Spectral Density (Welch, per dimension)
# =============================================================================

def compute_psd_per_dim(
    obs: np.ndarray, done: np.ndarray, *, fs: float, nperseg: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension Welch PSD averaged across episode segments.

    Each contiguous episode segment is processed independently (no Welch
    windows span the auto-reset). PSDs are then averaged across all segments
    weighted equally (one PSD per segment). For very short segments
    (< nperseg), Welch's nperseg is reduced to the segment length.

    Args:
        obs:  (n_eps, T, obs_dim)
        done: (n_eps, T) bool
        fs:   sampling frequency in Hz (= 1 / dt)
        nperseg: Welch window length (capped per-segment to len(seg))

    Returns:
        freqs: (n_freq_bins,) Hz, uniformly spaced
        psd:   (obs_dim, n_freq_bins) mean power spectral density
    """
    n_eps, T, obs_dim = obs.shape

    # Drop tiny ragged-tail segments (e.g. 2 steps from a partially-completed
    # episode at rollout end) before sizing nperseg. We require segments of
    # at least 16 steps to be considered "real", and use the shortest of
    # those to size the Welch window. Short segments are silently skipped in
    # the PSD averaging pass below.
    MIN_USABLE_SEG = 16
    seg_lens: list[int] = []
    for e in range(n_eps):
        for seg in segment_episode(obs[e], done[e], min_len=MIN_USABLE_SEG):
            seg_lens.append(len(seg))

    if not seg_lens:
        raise ValueError(
            f"No episode segments ≥ {MIN_USABLE_SEG} steps. "
            f"Reduce nperseg requirement or use longer episodes."
        )

    min_seg_len = min(seg_lens)
    nperseg_used = min(nperseg, min_seg_len)
    if nperseg_used < 8:
        # Welch needs reasonable window length to be meaningful.
        raise ValueError(
            f"Shortest usable segment is {min_seg_len} steps; need "
            f"at least 8 for meaningful Welch PSD. Use longer episodes."
        )
    n_segs_dropped_short = sum(
        1 for e in range(n_eps)
        for seg in segment_episode(obs[e], done[e], min_len=2)
        if len(seg) < MIN_USABLE_SEG
    )
    if n_segs_dropped_short > 0:
        print(f"  PSD: dropped {n_segs_dropped_short} segments shorter "
              f"than {MIN_USABLE_SEG} steps; kept {len(seg_lens)} "
              f"(min={min_seg_len}, max={max(seg_lens)})")

    psd_accum = None
    n_segments_used = 0
    freqs_ref = None

    for e in range(n_eps):
        for seg in segment_episode(obs[e], done[e], min_len=nperseg_used):
            # sp_signal.welch on (T, obs_dim) with axis=0 → returns
            # (n_freq_bins, obs_dim).
            freqs, psd = sp_signal.welch(
                seg, fs=fs, nperseg=nperseg_used, axis=0, scaling="density"
            )
            if psd_accum is None:
                psd_accum = psd.T.astype(np.float64)  # (obs_dim, n_freq_bins)
                freqs_ref = freqs.astype(np.float64)
            else:
                psd_accum += psd.T
            n_segments_used += 1

    if n_segments_used == 0:
        raise ValueError(
            f"All segments shorter than nperseg={nperseg_used}. "
            f"Reduce --num-episodes step count or change nperseg."
        )

    return freqs_ref, psd_accum / n_segments_used


# =============================================================================
# Effective rank (participation ratio of singular values)
# =============================================================================

def participation_ratio(values: np.ndarray) -> float:
    """Effective rank as participation ratio: (Σ s_i)² / Σ s_i².

    For uniform values (all equal), PR = N (full rank — broad spectrum).
    For one dominant value (rank-1 spectrum), PR ≈ 1.
    For sigma_i ∝ exp(-i/k) (exponential decay), PR ≈ k.
    """
    values = np.asarray(values, dtype=np.float64)
    s2 = np.sum(values * values)
    if s2 < 1e-30:
        return 0.0
    return float(np.sum(values) ** 2 / s2)


# =============================================================================
# End-to-end driver for one (env, seed)
# =============================================================================

def env_spectrum(
    env_name: str,
    *,
    mode: str = "dmdc",
    action_source: str = "random",
    policy_checkpoint: Optional[str] = None,
    policy_config: Optional[str] = None,
    deterministic_policy: bool = True,
    allow_deterministic_policy_dmdc: bool = False,
    normalize_actions: bool = True,
    action_scale_alpha: float = 1.0,
    include_bias: bool = False,
    verify_policy_eval: bool = True,
    holdout_mode: str = "episodes",
    holdout_frac: float = 0.1,
    split_before_subsample: bool = False,
    split_streaming: bool = False,
    backend: Optional[str],
    num_episodes: int,
    episode_length: int,
    num_parallel: int,
    K: int,
    rank: int,
    max_snapshots: Optional[int],
    nperseg: int,
    env_kwargs: Optional[dict],
    seed: int,
    max_snapshots_test: Optional[int] = None,
    verbose: bool = True,
) -> dict:
    """End-to-end pipeline: collect → embed → DMD/DMDc → PSD → effective rank.

    Args:
        mode: "dmdc" (default) for DMD-with-control (env-physics spectrum),
            or "closed_loop_dmd" for plain DMD (action-distribution-dependent).
        action_source: "random" (default; uniform [-1, 1] per dim) or
            "policy" (use a trained PPO checkpoint — yields ρ_trained for the
            skill-spectrum decomposition).
        policy_checkpoint: required when action_source="policy". Path to the
            orbax checkpoint dir.
        policy_config: optional. YAML config for the policy. If omitted and
            action_source="policy", we try ``<checkpoint_path>/../config.yaml``
            (the default save location used by ``PPOTrainer``).
        deterministic_policy: if True, use the mode of the action distribution.
    """
    if action_source not in ("random", "policy"):
        raise ValueError(
            f"Unknown action_source {action_source!r}. Use 'random' or 'policy'."
        )

    # HARD FAIL on the risky deterministic-policy + DMDc combo. With a
    # deterministic policy, a_t = π(s_t) is determined by s_t, so [X; U]
    # is (in the linear-fit sense) rank-deficient and DMDc may split the
    # closed-loop dynamics arbitrarily between A and B. Override with
    # --allow-deterministic-policy-dmdc if you understand the conditioning
    # diagnostics (cond_omega, dmdc_residual saved in the .npz).
    if (action_source == "policy"
            and mode == "dmdc"
            and deterministic_policy
            and not allow_deterministic_policy_dmdc):
        raise ValueError(
            "Refusing to run DMDc on deterministic-policy rollouts: with "
            "a_t = π(s_t), [X; U] is rank-deficient and the recovered A "
            "eigenvalues may not reflect the autonomous dynamics. Pick one:\n"
            "  (a) --stochastic-policy        (sample from the policy Gaussian)\n"
            "  (b) --mode closed_loop_dmd     (don't try to factor out actions)\n"
            "  (c) --allow-deterministic-policy-dmdc  (override; inspect "
            "cond(Ω) and DMDc residual in the .npz output to confirm "
            "conditioning is OK in your specific case)."
        )

    if verbose:
        print(f"[{env_name}/seed={seed}/mode={mode}/source={action_source}] "
              f"collecting {num_episodes} rollouts × {episode_length} steps ...")

    if action_source == "random":
        obs, done, actions, dt = collect_random_rollouts(
            env_name=env_name, backend=backend,
            num_episodes=num_episodes, episode_length=episode_length,
            num_parallel=num_parallel, seed=seed, env_kwargs=env_kwargs,
        )
    else:
        if policy_checkpoint is None:
            raise ValueError(
                "action_source='policy' requires --policy-checkpoint."
            )
        cfg_path = policy_config
        if cfg_path is None:
            # Default: config.yaml lives one dir above the checkpoint
            # (PPOTrainer.save default).
            cfg_path = str(Path(policy_checkpoint).parent / "config.yaml")
            if verbose:
                print(f"  (auto-resolved policy config: {cfg_path})")
        obs, done, actions, dt = collect_policy_rollouts(
            env_name=env_name,
            config_path=cfg_path,
            checkpoint_path=policy_checkpoint,
            num_episodes=num_episodes, episode_length=episode_length,
            num_parallel=num_parallel, seed=seed,
            deterministic=deterministic_policy,
        )
    obs_dim = obs.shape[2]

    # SAFETY: detect physics blow-ups before the silent-NaN-then-garbage
    # downstream pipeline kicks in. Some envs (notably mjx manipulation) can
    # produce non-finite obs under random actions if the simulation diverges.
    n_bad = int(np.sum(~np.isfinite(obs)))
    if n_bad > 0:
        # Identify which episodes are tainted and how many rows they affect.
        bad_per_ep = np.any(~np.isfinite(obs.reshape(obs.shape[0], -1)), axis=1)
        n_bad_eps = int(bad_per_ep.sum())
        raise ValueError(
            f"Collected obs contains {n_bad} non-finite values across "
            f"{n_bad_eps}/{obs.shape[0]} episodes. The env physics likely "
            f"diverged under random actions. Try a different backend, fewer "
            f"steps per episode, or restrict action range."
        )

    # Z-score normalization per dim. Preserves DMD eigenvalues (similarity
    # transform) while improving SVD conditioning.
    obs_flat = obs.reshape(-1, obs_dim)
    obs_mean = obs_flat.mean(axis=0).astype(np.float64)
    obs_std = obs_flat.std(axis=0).astype(np.float64)
    obs_std = np.where(obs_std > 1e-8, obs_std, 1.0)  # guard constant dims
    obs_norm = ((obs - obs_mean) / obs_std).astype(np.float32)

    # Action z-scoring (default on). Without it, action magnitudes (which can
    # be very different from obs magnitudes after obs z-scoring) dominate or
    # are dominated in the SVD of Ω = [X; αU]. Compute statistics on the
    # NON-DUMMY entries only — actions[:, 0] is a dummy zero from the rollout
    # convention (see collect_random_rollouts).
    action_dim = int(actions.shape[2])
    actions_real = actions[:, 1:, :].reshape(-1, action_dim)  # exclude dummy
    if normalize_actions:
        action_mean = actions_real.mean(axis=0).astype(np.float64)
        action_std = actions_real.std(axis=0).astype(np.float64)
        action_std = np.where(action_std > 1e-8, action_std, 1.0)
        # Apply to entire (obs-aligned) array, including the dummy at t=0
        # (the dummy isn't used by build_snapshot_pairs's K-onwards slicing).
        actions_norm = ((actions - action_mean) / action_std).astype(np.float32)
    else:
        action_mean = np.zeros(action_dim, dtype=np.float64)
        action_std = np.ones(action_dim, dtype=np.float64)
        actions_norm = actions

    if verbose:
        print(f"  obs_dim={obs_dim}, action_dim={action_dim}, "
              f"dt={dt:.4f}s (fs={1.0/dt:.2f} Hz), mode={mode}")
        print(f"  action_norm={normalize_actions}, "
              f"alpha={action_scale_alpha}, bias={include_bias}")
        if action_source == "policy":
            # Quick sanity: log action distribution stats so the user can spot
            # weird policy behavior (e.g., constant actions, saturated tanh).
            am, asd = actions_real.mean(), actions_real.std()
            sat = float(np.mean(np.abs(actions_real) > 0.95))
            print(f"  policy action stats: mean={am:.3f}, std={asd:.3f}, "
                  f"frac saturated (|a|>0.95): {sat:.3f}")

    rng = np.random.default_rng(seed)

    if split_before_subsample and split_streaming:
        raise ValueError(
            "Pick at most one: --split-before-subsample (build all → split "
            "→ subsample train) or --split-streaming (assign segments → "
            "build into pre-split buckets, never materializing the full "
            "unsplit set). They serve the same goal via different memory "
            "profiles; using both is incoherent."
        )
    if split_streaming and holdout_mode == "random_pairs":
        raise ValueError(
            "--split-streaming is incompatible with holdout_mode='random_pairs' "
            "(random-pair split requires the full unsplit set in memory). "
            "Use 'episodes' or 'contiguous_blocks'."
        )

    if split_streaming:
        # Streaming path: never materialize the unsplit pair set. Useful
        # for large humanoid-scale runs where the full Hankel matrix
        # exceeds RAM. Builds train/test buckets directly.
        actions_for_pairs = actions_norm if mode == "dmdc" else None
        if verbose:
            print(f"  streaming Hankel build + episode-aware split "
                  f"(holdout_mode={holdout_mode}, "
                  f"max_snapshots_train={max_snapshots}, "
                  f"max_snapshots_test={max_snapshots_test}) ...")
        (X1, X2, U, meta_train,
         X1_test, X2_test, U_test, meta_test) = build_snapshot_pairs_streaming(
            obs_norm, done, K=K,
            holdout_mode=holdout_mode, holdout_frac=holdout_frac,
            rng=rng, actions=actions_for_pairs,
            max_snapshots_train=max_snapshots,
            max_snapshots_test=max_snapshots_test,
        )
        # The streaming path produces the train/test split internally —
        # we skip the in-env_spectrum split logic below by setting
        # X1_all = X1 (placeholder) and the do_split flag accordingly.
        n_total = X1.shape[1] + (0 if X1_test is None else X1_test.shape[1])
        do_split = X1_test is not None
        snap_meta = meta_train  # for downstream "all snapshots" references
        if verbose:
            print(f"  streaming result: train={X1.shape[1]} "
                  f"test={(X1_test.shape[1] if X1_test is not None else 0)} pairs")
    else:
        # Standard path: build all pairs (optionally subsampling), then
        # split inside env_spectrum.
        if verbose:
            print(f"  building Hankel snapshots (K={K}, "
                  f"max_snapshots={max_snapshots}, "
                  f"split_before_subsample={split_before_subsample}) ...")
        initial_max = None if split_before_subsample else max_snapshots
        if mode == "dmdc":
            X1_all, X2_all, U_all, snap_meta = build_snapshot_pairs(
                obs_norm, done, K=K, max_snapshots=initial_max, rng=rng,
                actions=actions_norm,
            )
        elif mode == "closed_loop_dmd":
            X1_all, X2_all, U_all, snap_meta = build_snapshot_pairs(
                obs_norm, done, K=K, max_snapshots=initial_max, rng=rng,
                actions=None,
            )
        else:
            raise ValueError(
                f"Unknown mode {mode!r}. Use 'dmdc' or 'closed_loop_dmd'."
            )
        # In-env_spectrum split logic below handles X1_all → X1, X2_all → X2,
        # etc., plus train/test partitioning by holdout_mode.
        # X1, X2, U, meta_train, X1_test, X2_test, U_test, meta_test get set
        # there; we leave them undefined here so the existing block runs.
        X1 = X2 = U = None  # sentinel; populated by the split block

    if holdout_mode not in ("random_pairs", "episodes", "contiguous_blocks"):
        raise ValueError(
            f"Unknown holdout_mode={holdout_mode!r}. Use 'random_pairs', "
            f"'episodes', or 'contiguous_blocks'."
        )

    # If we used the streaming path above, X1/X2/U/meta_train/{X,U}_test
    # are already populated. Skip the in-env_spectrum split block.
    if not split_streaming:
        # ---- Standard split path: walk the unsplit pair set in memory. ----
        n_total = X1_all.shape[1]
        do_split = n_total >= 10
        if do_split:
            if holdout_mode == "random_pairs":
                n_holdout = max(1, int(round(holdout_frac * n_total)))
                perm = rng.permutation(n_total)
                test_idx = np.sort(perm[:n_holdout])
                train_idx = np.sort(perm[n_holdout:])
            elif holdout_mode == "episodes":
                ep_ids = snap_meta["episode_id"]
                unique_eps = np.unique(ep_ids)
                n_eps_total = len(unique_eps)
                if n_eps_total < 2:
                    raise ValueError(
                        f"holdout_mode='episodes' requires >= 2 distinct "
                        f"episode segments; got {n_eps_total}. Either "
                        f"increase --num-episodes / --episode-length, or "
                        f"switch to --holdout-mode contiguous_blocks or "
                        f"random_pairs."
                    )
                n_test_eps = max(1, int(np.ceil(holdout_frac * n_eps_total)))
                n_test_eps = min(n_test_eps, n_eps_total - 1)
                shuffled_eps = unique_eps.copy()
                rng.shuffle(shuffled_eps)
                test_eps = set(int(x) for x in shuffled_eps[:n_test_eps])
                test_mask = np.array(
                    [int(eid) in test_eps for eid in ep_ids], dtype=bool
                )
                test_idx = np.where(test_mask)[0]
                train_idx = np.where(~test_mask)[0]
                if verbose:
                    print(f"  holdout_mode=episodes: {n_test_eps}/{n_eps_total} "
                          f"episodes held out → "
                          f"{len(test_idx)}/{n_total} pairs in test")
            else:  # "contiguous_blocks"
                ep_ids = snap_meta["episode_id"]
                start_ts = snap_meta["start_t"]
                train_pieces, test_pieces = [], []
                for ep in np.unique(ep_ids):
                    ep_pair_idx = np.where(ep_ids == ep)[0]
                    ep_sorted = ep_pair_idx[np.argsort(start_ts[ep_pair_idx])]
                    n_ep = len(ep_sorted)
                    n_test_ep = int(round(holdout_frac * n_ep))
                    if n_test_ep <= 0:
                        train_pieces.append(ep_sorted)
                    else:
                        train_pieces.append(ep_sorted[: n_ep - n_test_ep])
                        test_pieces.append(ep_sorted[n_ep - n_test_ep :])
                train_idx = np.sort(np.concatenate(train_pieces))
                if test_pieces:
                    test_idx = np.sort(np.concatenate(test_pieces))
                else:
                    test_idx = np.array([], dtype=np.int64)
                    do_split = False
                if verbose and do_split:
                    print(f"  holdout_mode=contiguous_blocks: "
                          f"{len(test_idx)}/{n_total} late-time pairs held "
                          f"out (per-episode last {holdout_frac:.0%}).")

        if do_split and len(test_idx) > 0:
            X1 = X1_all[:, train_idx]
            X2 = X2_all[:, train_idx]
            U = U_all[:, train_idx] if U_all is not None else None
            X1_test = X1_all[:, test_idx]
            X2_test = X2_all[:, test_idx]
            U_test = U_all[:, test_idx] if U_all is not None else None
            meta_train = {k: v[train_idx] for k, v in snap_meta.items()}
            meta_test = {k: v[test_idx] for k, v in snap_meta.items()}
        else:
            X1, X2, U = X1_all, X2_all, U_all
            X1_test = X2_test = U_test = None
            meta_train, meta_test = snap_meta, None

        # Deferred subsampling (--split-before-subsample) on TRAIN only.
        if (split_before_subsample and max_snapshots is not None
                and X1.shape[1] > max_snapshots):
            sub_idx = rng.choice(
                X1.shape[1], size=max_snapshots, replace=False
            )
            sub_idx.sort()
            X1 = X1[:, sub_idx]
            X2 = X2[:, sub_idx]
            if U is not None:
                U = U[:, sub_idx]
            meta_train = {k: v[sub_idx] for k, v in meta_train.items()}
            if verbose:
                print(f"  post-split subsample: train {X1.shape[1]} pairs (capped)")
    if verbose:
        u_shape = U.shape if U is not None else None
        print(f"  X1 shape: {X1.shape} (~{X1.nbytes / 1e9:.2f} GB float32), "
              f"U shape: {u_shape}")

    # Spectrum.
    if mode == "dmdc":
        if verbose:
            print(f"  computing DMDc (rank={rank}) — eigenvalues of A in "
                  f"s_t+1 ≈ A·s_t + B·a_t"
                  f"{' + c' if include_bias else ''} ...")
        result = compute_dmdc(
            X1, X2, U, rank=rank, seed=seed,
            action_scale_alpha=action_scale_alpha,
            include_bias=include_bias,
        )
        eigvals = result["eigenvalues"]
        # Use SVs of X' for effective rank (characterizes state-output rank).
        sigvals = result["singular_values_Xprime"]
        sigvals_omega = result["singular_values_omega"]
        cond_omega = float(result["cond_omega"])
        dmdc_residual = float(result["dmdc_residual"])
        if verbose:
            print(f"  cond(Ω) = {cond_omega:.2e}, DMDc residual = "
                  f"{dmdc_residual:.4f}")
            if cond_omega > 1e8:
                print("  [WARN] cond(Ω) > 1e8 — Ω is severely rank-deficient. "
                      "DMDc A/B split may be unreliable. Consider "
                      "closed_loop_dmd or stochastic policy.")
            if dmdc_residual > 0.5:
                print(f"  [WARN] DMDc residual = {dmdc_residual:.2f} > 0.5 — "
                      f"poor linear fit. Spectrum may not be representative.")
    else:
        if verbose:
            print(f"  computing closed-loop DMD (rank={rank}) — eigenvalues "
                  f"of M in s_t+1 ≈ M·s_t (action-distribution-dependent) ...")
        result = compute_dmd(X1, X2, rank=rank, seed=seed)
        eigvals = result["eigenvalues"]
        sigvals = result["singular_values"]
        sigvals_omega = None
        cond_omega = None
        dmdc_residual = float(result["residual"])

    # Mode-level diagnostics (both modes).
    dmd_modes = result.get("modes")
    mode_amplitudes = result.get("mode_amplitudes")
    mode_energy = result.get("mode_energy")
    mode_timeseries = result.get("mode_timeseries")
    c_reduced = result.get("c_reduced")  # (r, 1) when DMDc include_bias=True
    Uhat_saved = result.get("Uhat")
    A_tilde_saved = result.get("A_tilde")
    B_reduced_saved = result.get("B_reduced")  # only DMDc

    # ---- Held-out one-step prediction residuals ----
    # Two flavors, both in NORMALIZED obs space:
    #   * holdout_residual_hankel_full: residual on the WHOLE Hankel-embedded
    #     state vector (K * obs_dim entries). Most of these entries are
    #     deterministic shifts of X1, so the residual is partly inflated by
    #     "we predicted what we already had" — interpret with care.
    #   * holdout_residual_next_obs_tail: residual on JUST the trailing
    #     obs_dim entries of X2_test, which represent the genuinely-new
    #     next obs (obs_{start_t + K}). This is the honest one-step-ahead
    #     prediction quality. Use this for cross-config comparison.
    holdout_residual_hankel_full = None
    holdout_residual_next_obs_tail = None
    if X1_test is not None and Uhat_saved is not None and A_tilde_saved is not None:
        z_test = Uhat_saved.T @ X1_test                # (r, n_test)
        if mode == "dmdc" and B_reduced_saved is not None and U_test is not None:
            U_test_scaled = U_test * float(action_scale_alpha)
            if include_bias:
                c_part = c_reduced.real if np.iscomplexobj(c_reduced) else c_reduced
                z_next = (
                    A_tilde_saved @ z_test
                    + B_reduced_saved @ U_test_scaled
                    + c_part
                )
            else:
                z_next = A_tilde_saved @ z_test + B_reduced_saved @ U_test_scaled
        else:
            z_next = A_tilde_saved @ z_test
        X2_test_pred = Uhat_saved @ z_next             # (n, n_test)

        denom_full = float(np.linalg.norm(X2_test))
        holdout_residual_hankel_full = float(
            np.linalg.norm(X2_test - X2_test_pred) / max(denom_full, 1e-12)
        )

        # Tail residual: extract the last obs_dim rows = obs at end_t (the
        # "newly arrived" frame in X2's window). The earlier rows are just
        # shifted from X1 and would inflate the apparent prediction quality.
        if X2_test.shape[0] >= obs_dim:
            tail_pred = X2_test_pred[-obs_dim:, :]
            tail_true = X2_test[-obs_dim:, :]
            denom_tail = float(np.linalg.norm(tail_true))
            holdout_residual_next_obs_tail = float(
                np.linalg.norm(tail_true - tail_pred) / max(denom_tail, 1e-12)
            )

        if verbose:
            print(
                f"  held-out residual (hankel_full,  "
                f"{X1_test.shape[1]} test pairs, "
                f"{holdout_mode}): {holdout_residual_hankel_full:.4f}"
            )
            if holdout_residual_next_obs_tail is not None:
                print(
                    f"  held-out residual (next_obs_tail, last {obs_dim} dims): "
                    f"{holdout_residual_next_obs_tail:.4f}"
                )

    # Eigenvalue → frequency conversion.
    eig_mag = np.abs(eigvals)
    eig_arg = np.angle(eigvals)
    # Frequency in Hz (only meaningful if |λ| ≈ 1; modes with |λ| << 1 decay
    # before completing one cycle).
    freqs_hz = eig_arg / (2.0 * np.pi * dt)
    growth_rates = np.log(np.maximum(eig_mag, 1e-12)) / dt

    # 2D spectral density on (|λ|, freq_Hz) — the principled object for
    # comparing spectra across seeds / envs / modes.
    spectral_density, r_edges, omega_edges = compute_spectral_density_2d(
        eigvals, dt=dt, n_r=20, n_omega=40, r_max=1.2
    )

    # Per-dim Welch PSD.
    if verbose:
        print(f"  computing per-dim Welch PSD (nperseg={nperseg}) ...")
    psd_freqs, psd_per_dim = compute_psd_per_dim(
        obs_norm, done, fs=1.0 / dt, nperseg=nperseg
    )

    # Effective rank from singular value spectrum.
    eff_rank = participation_ratio(sigvals)

    if verbose:
        print(f"  effective_rank: {eff_rank:.2f} / {len(sigvals)}")
        print(f"  top |λ|:        {eig_mag[:5]}")
        print(f"  top freq(Hz):   {freqs_hz[:5]}")

    out = {
        # ---- metadata ----
        "env_name": np.array(env_name),
        "mode": np.array(mode),
        "action_source": np.array(action_source),
        "num_episodes": np.int64(num_episodes),
        "episode_length": np.int64(episode_length),
        "obs_dim": np.int64(obs_dim),
        "action_dim": np.int64(actions.shape[2]),
        "K": np.int64(K),
        "rank": np.int64(rank),
        "dt": np.float64(dt),
        "seed": np.int64(seed),
        # ---- spectrum output ----
        "eigenvalues": eigvals,                    # complex128 (≤rank,)
        "eigenvalue_magnitudes": eig_mag,           # float64
        "frequencies_hz": freqs_hz,                 # float64
        "growth_rates": growth_rates,               # float64
        "singular_values": sigvals,                 # float64 — for eff_rank
        "effective_rank": np.float64(eff_rank),
        # ---- 2D spectral density (for comparison / clustering) ----
        "spectral_density_rw": spectral_density,    # (n_r, n_omega)
        "spectral_density_r_edges": r_edges,        # (n_r + 1,)
        "spectral_density_omega_edges": omega_edges,  # (n_omega + 1,) Hz
        # ---- PSD output ----
        "psd_freqs": psd_freqs,                     # (n_freq_bins,)
        "psd_per_dim": psd_per_dim,                 # (obs_dim, n_freq_bins)
        # ---- normalization stats ----
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "action_mean": action_mean,
        "action_std": action_std,
        "normalize_actions": np.bool_(normalize_actions),
        "action_scale_alpha": np.float64(action_scale_alpha),
        "include_bias": np.bool_(include_bias),
    }
    if sigvals_omega is not None:
        out["singular_values_omega"] = sigvals_omega
    if cond_omega is not None:
        out["cond_omega"] = np.float64(cond_omega)
    if dmdc_residual is not None:
        out["dmdc_residual"] = np.float64(dmdc_residual)
    # Save modes / amplitudes / energy when the lower-level routine returned
    # them (always with the new compute_dmd/dmdc; absent for stale code paths).
    if dmd_modes is not None:
        out["dmd_modes"] = dmd_modes               # complex (n, r)
    if mode_amplitudes is not None:
        out["mode_amplitudes"] = mode_amplitudes   # complex (r,)
    if mode_energy is not None:
        out["mode_energy"] = mode_energy           # float (r,)
    if mode_timeseries is not None:
        out["mode_timeseries"] = mode_timeseries   # complex (r, m)
    if c_reduced is not None:
        out["c_reduced"] = c_reduced               # complex (r, 1) [DMDc bias]
    if Uhat_saved is not None:
        out["Uhat"] = Uhat_saved                    # (n, r) state basis
    if A_tilde_saved is not None:
        out["A_tilde"] = A_tilde_saved              # (r, r) reduced operator
    if B_reduced_saved is not None:
        out["B_reduced"] = B_reduced_saved          # (r, q) DMDc only
    if holdout_residual_hankel_full is not None:
        out["holdout_residual_hankel_full"] = np.float64(holdout_residual_hankel_full)
        out["holdout_n_test_pairs"] = np.int64(X1_test.shape[1])
        out["holdout_mode"] = np.array(holdout_mode)
    if holdout_residual_next_obs_tail is not None:
        out["holdout_residual_next_obs_tail"] = np.float64(holdout_residual_next_obs_tail)

    # Per-pair snapshot metadata, aligned with whatever was used in the fit
    # (after subsampling). Useful downstream for SAE alignment, contiguous-
    # block visualizations, and reproducing the train/test split.
    for k in ("episode_id", "start_t", "end_t",
              "rollout_id", "segment_start_t", "segment_end_t"):
        out[f"snapshot_{k}"] = meta_train[k].astype(np.int32)
    if meta_test is not None:
        for k in ("episode_id", "start_t", "end_t",
                  "rollout_id", "segment_start_t", "segment_end_t"):
            out[f"snapshot_test_{k}"] = meta_test[k].astype(np.int32)

    # Scale-aware time-integrated mode energy (preferred for phase ranking).
    #     mode_energy_ts[i] = ||Φ_i||² · Σ_t |z_i(t)|²
    # This is the actual variance contribution of mode i to the data:
    # ||Φ_i z_i^T||_F² = ||Φ_i||² · ||z_i||². Without the ||Φ_i||² scaling,
    # modes with small spatial norm but large modal coordinates would be
    # ranked artificially high. ``mode_norms_sq`` is computed from the saved
    # complex modes.
    if mode_timeseries is not None and dmd_modes is not None:
        mode_norms_sq = np.sum(
            np.abs(dmd_modes) ** 2, axis=0
        ).astype(np.float64)  # (r,)
        z_norms_sq = np.sum(
            np.abs(mode_timeseries) ** 2, axis=1
        ).astype(np.float64)  # (r,)
        out["mode_energy_timeseries"] = mode_norms_sq * z_norms_sq

    return out


# =============================================================================
# Stability validation across seeds (H-spec1 test)
# =============================================================================

def run_stability_validation(spectra: list[dict]) -> dict:
    """H-spec1 test: pairwise cosine similarity of 2D spectral densities
    across reseeds.

    Compares the (|λ|, freq_Hz) histograms — the principled object for
    spectral comparison. Eigenvalues are unordered points in ℂ; sorted-by-
    magnitude element-wise comparison (the previous version) is statistically
    incorrect and over-reports similarity.

    Returns dict with mean/min/max/pairwise sims plus PASS/FAIL flag against
    the H-spec1 threshold of 0.85 (cosine similarity).
    """
    import itertools

    sims = []
    for i, j in itertools.combinations(range(len(spectra)), 2):
        sim = spectral_density_distance(
            spectra[i]["spectral_density_rw"],
            spectra[j]["spectral_density_rw"],
            metric="cosine_sim",
        )
        sims.append(sim)
    sims_arr = np.array(sims, dtype=np.float64)
    return {
        "stability_cosine_sims": sims_arr,
        "stability_mean": float(sims_arr.mean()),
        "stability_min": float(sims_arr.min()),
        "stability_max": float(sims_arr.max()),
        "stability_h_spec1_pass": bool(sims_arr.mean() >= 0.85),
    }


# =============================================================================
# CLI
# =============================================================================

def _parse_env_kwargs(s: Optional[str]) -> dict:
    """Parse ``--env-kwargs key=val,key=val`` strings into a dict.

    Values are auto-coerced: ``true``/``false`` → bool, integer-looking →
    int, else string.
    """
    if not s:
        return {}
    out = {}
    for kv in s.split(","):
        if "=" not in kv:
            raise ValueError(f"Bad --env-kwargs token (need key=value): {kv!r}")
        k, v = kv.split("=", 1)
        v_low = v.strip().lower()
        if v_low in ("true", "false"):
            out[k.strip()] = v_low == "true"
        else:
            try:
                out[k.strip()] = int(v)
            except ValueError:
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    out[k.strip()] = v
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--env", required=True, help="JaxGCRL env name")
    p.add_argument("--backend", default=None, help="brax backend override")
    p.add_argument(
        "--env-kwargs", default=None,
        help="Comma-separated key=value (e.g. dense_reward=true)",
    )
    p.add_argument(
        "--mode", default="dmdc", choices=("dmdc", "closed_loop_dmd"),
        help="Spectrum mode. 'dmdc' (default) factors action effect out via "
             "Proctor 2016 DMDc; eigenvalues are of the autonomous A in "
             "s_t+1 ≈ A·s_t + B·a_t. 'closed_loop_dmd' fits s_t+1 ≈ M·s_t "
             "directly — convolves env physics with action distribution.",
    )
    p.add_argument(
        "--action-source", default="random", choices=("random", "policy"),
        help="Action distribution for rollouts. 'random' (default) uses "
             "uniform [-1,1]; 'policy' uses a trained PPO checkpoint and "
             "yields ρ_trained for skill-spectrum analysis.",
    )
    p.add_argument(
        "--policy-checkpoint", default=None,
        help="Required when --action-source policy. Path to orbax checkpoint dir.",
    )
    p.add_argument(
        "--policy-config", default=None,
        help="Optional YAML for policy. Defaults to <ckpt-parent>/config.yaml.",
    )
    p.add_argument(
        "--stochastic-policy", action="store_true",
        help="If set, sample from policy Gaussian instead of taking the mode.",
    )
    p.add_argument(
        "--allow-deterministic-policy-dmdc", action="store_true",
        help="Override the hard-fail when combining "
             "(action_source=policy, deterministic, mode=dmdc). Use only "
             "if you understand the conditioning diagnostics.",
    )
    # DMDc model knobs.
    p.add_argument(
        "--no-action-normalize", action="store_true",
        help="Disable z-score normalization of actions before DMDc. "
             "Default is to z-score so action and (z-scored) state magnitudes "
             "are comparable in Ω = [X; αU].",
    )
    p.add_argument(
        "--action-scale-alpha", type=float, default=1.0,
        help="Multiply (z-scored) actions by this scalar in Ω = [X; αU]. "
             "Tunes the relative weight of state vs action variance in the "
             "SVD. Default 1.0.",
    )
    p.add_argument(
        "--include-bias", action="store_true",
        help="Add an intercept term: model is s_t+1 ≈ A·s_t + B·a_t + c. "
             "Default off (z-scoring usually makes c ≈ 0).",
    )
    # Hold-out split.
    p.add_argument(
        "--holdout-mode", default="episodes",
        choices=("random_pairs", "episodes", "contiguous_blocks"),
        help="Train/test split for the held-out residual. 'episodes' "
             "(default) holds out entire trajectory chunks — honest "
             "generalization. 'random_pairs' is optimistic (temporal "
             "leakage). 'contiguous_blocks' holds out late-time pairs.",
    )
    p.add_argument(
        "--holdout-frac", type=float, default=0.1,
        help="Fraction of pairs (or episodes) reserved for the held-out "
             "residual. Default 0.1.",
    )
    p.add_argument(
        "--split-before-subsample", action="store_true",
        help="Build all snapshot pairs first (no subsample), then split "
             "train/test by holdout_mode, then subsample only TRAIN. "
             "Recommended for paper runs at moderate scale (the unsplit "
             "set fits in memory).",
    )
    p.add_argument(
        "--split-streaming", action="store_true",
        help="Split-aware bucketed Hankel construction: assign segments to "
             "train/test BEFORE building any Hankel matrix, then feed "
             "per-segment batches into pre-split sinks. Each sink is "
             "either a list-buffer (unbounded, peak = bucket size) or a "
             "reservoir (Vitter's Algorithm R, peak = max_K). Set BOTH "
             "--max-snapshots and --max-snapshots-test to get a truly "
             "memory-bounded path: O(K_train + K_test + one_segment). "
             "If only --max-snapshots is set, the test bucket grows with "
             "total test pairs. Incompatible with --holdout-mode "
             "random_pairs.",
    )
    # Rollout settings.
    p.add_argument("--num-episodes", type=int, default=200,
                   help="Number of random-action rollouts (default 200; "
                        "ROADMAP target is 1000)")
    p.add_argument("--episode-length", type=int, default=1001,
                   help="Steps per rollout (default 1001 to match training).")
    p.add_argument("--num-parallel", type=int, default=32,
                   help="Parallel envs per batch.")
    # DMD / SVD settings.
    p.add_argument("--K", type=int, default=32,
                   help="Hankel time-lag (default 32, matches policy history).")
    p.add_argument("--rank", type=int, default=64,
                   help="DMD truncation rank (default 64).")
    p.add_argument("--max-snapshots", type=int, default=50000,
                   help="Cap on TRAIN snapshot pairs after Hankel embedding "
                        "(memory bound). Default 50k → ~3.4 GB float64 at "
                        "K=32, obs_dim=271.")
    p.add_argument("--max-snapshots-test", type=int, default=None,
                   help="Cap on TEST snapshot pairs (held-out residual). "
                        "Default None (keep all test pairs). Set when test "
                        "set is also large enough to matter for memory "
                        "(streaming split path with reservoir sampling).")
    # PSD settings.
    p.add_argument("--nperseg", type=int, default=256,
                   help="Welch window length (capped to shortest segment).")
    # I/O.
    p.add_argument("--output", type=Path, default=None,
                   help="Output .npz path (default data/env_spectra/{env}.npz).")
    # Stability test.
    p.add_argument("--validate-stability", type=int, default=1,
                   help="If > 1, run that many seeds and report H-spec1 "
                        "cosine similarity of |eigenvalues|.")
    p.add_argument("--seed", type=int, default=0,
                   help="Base PRNG seed (per-seed runs use seed, seed+1, ...).")
    args = p.parse_args()

    env_kwargs = _parse_env_kwargs(args.env_kwargs)

    n_seeds = max(1, args.validate_stability)
    spectra = []
    for s in range(n_seeds):
        if n_seeds > 1:
            print(f"\n=== seed {s + 1}/{n_seeds} ===")
        spec = env_spectrum(
            env_name=args.env, mode=args.mode,
            action_source=args.action_source,
            policy_checkpoint=args.policy_checkpoint,
            policy_config=args.policy_config,
            deterministic_policy=not args.stochastic_policy,
            allow_deterministic_policy_dmdc=args.allow_deterministic_policy_dmdc,
            normalize_actions=not args.no_action_normalize,
            action_scale_alpha=args.action_scale_alpha,
            include_bias=args.include_bias,
            holdout_mode=args.holdout_mode,
            holdout_frac=args.holdout_frac,
            split_before_subsample=args.split_before_subsample,
            split_streaming=args.split_streaming,
            backend=args.backend,
            num_episodes=args.num_episodes,
            episode_length=args.episode_length,
            num_parallel=args.num_parallel,
            K=args.K, rank=args.rank,
            max_snapshots=args.max_snapshots,
            max_snapshots_test=args.max_snapshots_test,
            nperseg=args.nperseg,
            env_kwargs=env_kwargs,
            seed=args.seed + s,
            verbose=True,
        )
        spectra.append(spec)

    # Aggregate across seeds.
    if n_seeds > 1:
        stability = run_stability_validation(spectra)
        print(f"\n=== H-spec1 stability test ({n_seeds} seeds, "
              f"mode={args.mode}) ===")
        print(f"  spectral-density cosine_sim: mean={stability['stability_mean']:.4f}, "
              f"min={stability['stability_min']:.4f}, "
              f"max={stability['stability_max']:.4f}")
        print(f"  H-spec1 (≥ 0.85): "
              f"{'PASS' if stability['stability_h_spec1_pass'] else 'FAIL'}")
        # Save first seed's spectrum + stability metrics.
        out_dict = {**spectra[0], **stability}
    else:
        out_dict = spectra[0]

    out = args.output or (Path("data/env_spectra") / f"{args.env}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)

    # ``np.savez`` accepts complex arrays directly; only string fields need
    # to be cast to ``np.array`` (already done above). Drop scalar None's.
    np.savez(
        out,
        **{k: v for k, v in out_dict.items() if v is not None},
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
