#!/usr/bin/env python3
"""Roll out a trained PPO policy for one episode and save as HTML + MP4.

Visualization for the "hero" policy: loads a checkpoint, runs one deterministic
episode in the underlying Brax env, captures pipeline_state at each step, and
dumps:
  * HTML: interactive 3D viewer via ``brax.io.html.render``
  * MP4: video via ``brax.io.image.render_array`` + ``imageio``

Usage (humanoid-stu-d8-s0 hero):
    uv run --extra rl python analysis/render_rollout.py \\
        configs/rl-ablations/humanoid-stu.yaml \\
        --resume-from runs/niche-map/humanoid-stu-d8-s0/step_00000976 \\
        --output-prefix /tmp/hero_humanoid_stu_d8_s0

Produces <prefix>.html and <prefix>.mp4. Open the HTML in a browser; the MP4
is a direct video file for the paper / slides.

Runs CPU-side by default to avoid contending for ailab GPUs while wave 1 runs.
Set CUDA_VISIBLE_DEVICES= (empty) before running for clean CPU execution.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from stj.rl import PPOTrainer, RLTrainConfig
from stj.rl.history import history_seed, history_step, init_history
from stj.rl.normalizer import normalize


LOGGER = logging.getLogger("render_rollout")


def _load_trainer(config_path: str, resume_from: str, env_name: str | None = None) -> PPOTrainer:
    overrides = [
        f"checkpoint.resume_from={resume_from}",
        "wandb.enabled=false",
        "data.num_envs=1",   # single-env rollout
    ]
    if env_name is not None:
        overrides.append(f"data.env_name={env_name}")
    cfg = RLTrainConfig.load(config_path, overrides=overrides)
    return PPOTrainer(cfg)


def _rollout_trajectory(trainer: PPOTrainer, *, seed: int, max_steps: int):
    """Run one deterministic episode, return list of pipeline_states + stats."""
    cfg = trainer.cfg
    env = trainer.env  # training-wrapped env, num_envs=1
    actor_critic = trainer.actor_critic

    # Initialize.
    keys = jax.random.split(jax.random.PRNGKey(seed), 1)
    env_state = env.reset(keys)
    obs_raw = env_state.obs
    obs_n = (
        normalize(trainer.running_stats, obs_raw, clip=cfg.data.obs_clip)
        if cfg.data.normalize_obs else obs_raw
    )
    history = init_history(1, cfg.data.history_len, trainer.obs_dim)
    history = history_seed(history, obs_n)

    # JIT a single step.
    @jax.jit
    def policy_step(env_state, history):
        mean, _log_std, _V = actor_critic.forward_all(
            history.buffer, deterministic=True,
        )
        action = jnp.tanh(mean) if cfg.ppo.action_squash else mean
        new_env_state = env.step(env_state, action)
        obs_raw = new_env_state.obs
        obs_n = (
            normalize(trainer.running_stats, obs_raw, clip=cfg.data.obs_clip)
            if cfg.data.normalize_obs else obs_raw
        )
        new_history = history_step(history, obs_n, new_env_state.done)
        return new_env_state, new_history

    # Collect pipeline_states for rendering. env_state.pipeline_state has
    # batch dim 1; we un-batch at render time.
    pipeline_states = [env_state.pipeline_state]
    returns_so_far = 0.0
    steps = 0
    for t in range(max_steps):
        env_state, history = policy_step(env_state, history)
        pipeline_states.append(env_state.pipeline_state)
        returns_so_far += float(env_state.reward[0])
        steps += 1
        if bool(env_state.done[0]):
            LOGGER.info("episode terminated at step %d (reward so far %.1f)", t, returns_so_far)
            break
    LOGGER.info("rollout done: %d steps, cumulative return %.1f", steps, returns_so_far)
    return pipeline_states, steps, returns_so_far


def _unbatch_state(state):
    """Remove leading batch dim of size 1 from a pipeline_state pytree."""
    return jax.tree_util.tree_map(lambda x: x[0] if x.ndim > 0 else x, state)


def _raw_sys(trainer: PPOTrainer):
    """Get the underlying brax sys (post-mjcf load) for rendering.

    The training-wrapped env's .sys is unchanged from the raw env — both
    hold the same System. Accessing .unwrapped walks through any wrappers.
    """
    env = trainer.env
    while hasattr(env, "env"):
        env = env.env
    return env.sys


def save_html(pipeline_states, sys, out_path: Path) -> None:
    from brax.io import html

    states_unbatched = [_unbatch_state(s) for s in pipeline_states]
    html_str = html.render(sys, states_unbatched, height=640)
    out_path.write_text(html_str)
    LOGGER.info("wrote HTML: %s", out_path)


def save_mp4(pipeline_states, sys, out_path: Path, *, fps: int = 30) -> None:
    from brax.io import image
    import imageio

    states_unbatched = [_unbatch_state(s) for s in pipeline_states]
    LOGGER.info("rendering %d frames (CPU MuJoCo) ...", len(states_unbatched))
    frames = image.render_array(sys, states_unbatched, width=640, height=480)
    # frames is a list of (H, W, 3) uint8 arrays.
    frames_np = np.asarray(frames)
    LOGGER.info("writing MP4 (%d frames, fps=%d) ...", len(frames_np), fps)
    imageio.mimsave(str(out_path), frames_np, fps=fps, macro_block_size=1)
    LOGGER.info("wrote MP4:  %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to YAML config.")
    parser.add_argument("--resume-from", required=True, help="Checkpoint directory.")
    parser.add_argument(
        "--env-name", type=str, default=None,
        help="Override data.env_name (needed when the YAML base env differs from the checkpoint's training env).",
    )
    parser.add_argument(
        "--output-prefix", type=Path, required=True,
        help="Write <prefix>.html and <prefix>.mp4",
    )
    parser.add_argument("--seed", type=int, default=0, help="Env reset seed.")
    parser.add_argument("--max-steps", type=int, default=1001, help="Max rollout length.")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--skip-mp4", action="store_true",
        help="Only save HTML (MP4 rendering is slow on CPU).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s| %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )

    LOGGER.info("loading trainer + checkpoint ...")
    trainer = _load_trainer(args.config, args.resume_from, env_name=args.env_name)
    LOGGER.info(
        "env=%s mixer=%s n_layers=%d",
        trainer.cfg.data.env_name,
        trainer.cfg.model.block_type,
        trainer.cfg.model.n_layers,
    )

    pipeline_states, steps, ret = _rollout_trajectory(
        trainer, seed=args.seed, max_steps=args.max_steps,
    )

    sys = _raw_sys(trainer)

    html_path = Path(str(args.output_prefix) + ".html")
    save_html(pipeline_states, sys, html_path)

    if not args.skip_mp4:
        mp4_path = Path(str(args.output_prefix) + ".mp4")
        save_mp4(pipeline_states, sys, mp4_path, fps=args.fps)

    print()
    print(f"Rollout: {steps} steps, cumulative return {ret:.1f}")
    print(f"HTML: {html_path}")
    if not args.skip_mp4:
        print(f"MP4:  {Path(str(args.output_prefix) + '.mp4')}")


if __name__ == "__main__":
    main()
