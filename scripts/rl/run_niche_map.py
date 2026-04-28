#!/usr/bin/env python3
"""Emit a joblist for the 3-depth niche map (PLAN §6.1).

Writes one sbatch invocation per line to a text file, which is then fed to
``scripts/rl/slurm/submit_with_polling.sh`` to submit under the SLURM QOS cap.

Usage:
    python scripts/rl/run_niche_map.py --output runs/niche-map/joblist.txt
    bash scripts/rl/slurm/submit_with_polling.sh runs/niche-map/joblist.txt

The default sweep is 18 envs × 7 mixers × 3 depths × 5 seeds = 1890 jobs.
Use ``--envs``, ``--mixers``, ``--depths``, ``--seeds`` to restrict.
"""
from __future__ import annotations

import argparse
from pathlib import Path

# Reuse the canonical env / mixer catalog from make_configs.
from make_configs import ALL_ENVS, HELD_OUT_ENVS, MIXERS, TIER_A_DEFAULT_DEPTH


REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = "scripts/rl/slurm/train_ppo.sbatch"

# Brax-matched hyperparams (locked by the K-sweep + mini-pilot on 2026-04-18).
# These apply to EVERY PPO run in the niche map.
#
# 2026-04-20: kept total_env_steps=10M (fits ailab walls) but raised logging
# density: log_every=1 (~976 lines/run) + eval_every_env_steps=500k (20 eval
# points/run). Wave 1 was submitted before this change and keeps coarser
# logging; all future sweeps (wave 2, H5a, H5c) get dense logs.
SHARED_OVERRIDES = [
    "total_env_steps=10000000",       # 10M — fits ailab wall limits
    "data.num_envs=2048",
    "ppo.rollout_len=5",
    "ppo.num_minibatches=32",
    "ppo.gamma=0.97",
    "ppo.entropy_coef=0.01",
    "ppo.entropy_coef_end=0.01",
    "ppo.target_kl=0.015",             # per-epoch KL early-stop threshold
    "log_every=1",                     # every actor_step → ~976 lines/run (10M / 10240)
    "eval.eval_every_env_steps=500000",  # 20 eval points per 10M run
    "wandb.enabled=false",
]

# JaxGCRL envs that SUPPORT dense_reward=True (either natively or via our
# ArmEnvs patch). For flat PPO, dense_reward is required — sparse envs
# flatline at return=0 in ≤ 10 M steps.
SWITCHABLE_JAXGCRL_ENVS: set[str] = {
    # S (locomotion)
    "ant", "ant_random_start", "ant_ball", "ant_push", "humanoid",
    "cheetah", "reacher",
    # pushers / manipulation
    "pusher_easy", "pusher_hard", "pusher_reacher",
    # arm family (all via our ArmEnvs.dense_reward patch)
    "arm_reach", "arm_grasp",
    "arm_push_easy", "arm_push_hard",
    "arm_binpick_easy", "arm_binpick_hard",
    # mazes with switchable dense
    "ant_ball_big_maze", "ant_u_maze", "ant_big_maze", "ant_hardest_maze",
}

# JaxGCRL envs that are ALWAYS dense (no dense_reward kwarg) — passing one
# would TypeError. These need an empty env_kwargs.
ALWAYS_DENSE_JAXGCRL_ENVS: set[str] = {
    "simple_u_maze", "simple_big_maze", "simple_hardest_maze",
    "humanoid_u_maze", "humanoid_big_maze", "humanoid_hardest_maze",
    "pusher2",
}


def _env_kwargs_overrides(env: str) -> list[str]:
    """Emit the correct env_kwargs OmegaConf overrides for this env.

    OmegaConf's dotlist does NOT parse inline ``{key:value}`` dicts — it treats
    the whole string as a single key. We must use dot-notation
    (``data.env_kwargs.dense_reward=true``) to set nested keys.

    - Brax native (``brax_*``): no env_kwargs needed (native dense).
    - JaxGCRL switchable: set ``data.env_kwargs.dense_reward=true``.
    - JaxGCRL always-dense: nothing (they don't accept dense_reward, passing
      would TypeError on env construction).
    """
    if env.startswith("brax_"):
        return []
    if env in SWITCHABLE_JAXGCRL_ENVS:
        return ["data.env_kwargs.dense_reward=true"]
    if env in ALWAYS_DENSE_JAXGCRL_ENVS:
        return []
    # Fall through: assume switchable.
    return ["data.env_kwargs.dense_reward=true"]


def _config_path(mixer: str, depth: int) -> str:
    """Config filename scheme: default-depth is unsuffixed, others get -d{N}."""
    if depth == TIER_A_DEFAULT_DEPTH:
        return f"configs/rl-ablations/ant-{mixer}.yaml"
    return f"configs/rl-ablations/ant-{mixer}-d{depth}.yaml"


def emit_joblist(
    envs: list[str],
    mixers: list[str],
    depths: list[int],
    seeds: list[int],
    run_group: str,
    time_limit: str,
    partition: str,
) -> list[str]:
    lines: list[str] = []
    for env in envs:
        for mixer in mixers:
            for depth in depths:
                for seed in seeds:
                    run_name = f"{run_group}-{env}-{mixer}-d{depth}-s{seed}"
                    save_dir = f"runs/{run_group}/{env}-{mixer}-d{depth}-s{seed}"
                    sbatch_args = [
                        f"--job-name={run_name}",
                        f"--time={time_limit}",
                        f"--partition={partition}",
                        TEMPLATE,
                        _config_path(mixer, depth),
                        *SHARED_OVERRIDES,
                        *_env_kwargs_overrides(env),
                        f"data.env_name={env}",
                        f"seed={seed}",
                        f"checkpoint.save_dir={save_dir}",
                        f"run_name={run_name}",
                    ]
                    lines.append(" ".join(sbatch_args))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "runs/niche-map/joblist.txt",
        help="Output joblist file path.",
    )
    parser.add_argument(
        "--envs", nargs="+", default=None,
        help="Env names (defaults to all 18 main-sweep envs from make_configs.ALL_ENVS).",
    )
    parser.add_argument(
        "--mixers", nargs="+", default=list(MIXERS.keys()),
        help="Mixer names (default: all 7).",
    )
    parser.add_argument(
        "--depths", nargs="+", type=int, default=[4, 8, 16],
        help="n_layers values (default: 4, 8, 16 for 3-depth niche map).",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
        help="Seeds (default: 5 seeds).",
    )
    parser.add_argument(
        "--include-held-out", action="store_true",
        help="Also include the 5 held-out compound envs.",
    )
    parser.add_argument(
        "--run-group", type=str, default="niche-map",
        help="Prefix for checkpoint dirs and W&B run names.",
    )
    parser.add_argument("--time", type=str, default="1:30:00", help="SLURM --time per job.")
    parser.add_argument("--partition", type=str, default="ailab", help="SLURM --partition.")
    args = parser.parse_args()

    envs = list(args.envs) if args.envs else list(ALL_ENVS)
    if args.include_held_out:
        envs = envs + [e for e in HELD_OUT_ENVS if e not in envs]

    lines = emit_joblist(
        envs=envs,
        mixers=args.mixers,
        depths=args.depths,
        seeds=args.seeds,
        run_group=args.run_group,
        time_limit=args.time,
        partition=args.partition,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} jobs to {args.output}")
    print(f"  envs:   {len(envs)}  ({', '.join(envs[:5])}{'...' if len(envs) > 5 else ''})")
    print(f"  mixers: {len(args.mixers)}  ({', '.join(args.mixers)})")
    print(f"  depths: {args.depths}")
    print(f"  seeds:  {args.seeds}")
    print()
    print(f"Submit with:")
    print(f"  bash scripts/rl/slurm/submit_with_polling.sh {args.output}")


if __name__ == "__main__":
    main()
