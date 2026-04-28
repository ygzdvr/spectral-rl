#!/usr/bin/env python3
"""Emit a joblist for the width-vs-depth Pareto sweep (H5a, PLAN §6.5).

At fixed Tier-A param budget (~500 K per actor/critic), sweep 5 iso-param
allocations of (d_model, n_layers) along the Pareto contour and compare per
mixer family across 3 primitive-representative envs.

Grid per PLAN §6.5 table:
  | Allocation | d_model | n_layers | Rough params (attn) |
  |    Wide    |   256   |    2     |      ~530 K         |
  |  Default   |   128   |    4     |      ~535 K         |
  | Balanced   |    96   |    8     |      ~500 K         |
  |    Deep    |    72   |   16     |      ~520 K         |
  | Very deep  |    48   |   32     |      ~470 K         |

Total: 5 allocations × 7 mixers × 3 envs × 5 seeds = 525 jobs.

Usage:
    python scripts/rl/run_width_depth_pareto.py --output runs/pareto/joblist.txt
    bash scripts/rl/slurm/submit_with_polling.sh runs/pareto/joblist.txt

H5a prediction (PLAN §2):
  STU prefers deep-narrow; attention prefers wide-shallow; mamba sits between.
  Argmax (d_model, n_layers) allocation differs per mixer on ≥ 2 of 3 mixers
  × ≥ 1 env, with reward gap at wrong allocation > 1.5× seed-noise.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from make_configs import MIXERS
from run_niche_map import (
    ALWAYS_DENSE_JAXGCRL_ENVS,
    SHARED_OVERRIDES,
    SWITCHABLE_JAXGCRL_ENVS,
    _env_kwargs_overrides,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = "scripts/rl/slurm/train_ppo.sbatch"

# The 5 iso-param allocations along the ~500 K contour (PLAN §6.5 table).
# d_model used verbatim for all 7 mixers — mamba-family divisibility
# constraint (d_model % 8 == 0) is satisfied for all 5 values below.
# Param counts drift ±10% per mixer; this is acceptable for the Pareto study
# since we're comparing across allocations within a mixer, not across mixers.
ALLOCATIONS: list[tuple[str, int, int]] = [
    # (label,      d_model, n_layers)
    ("wide",       256,     2),
    ("default",    128,     4),
    ("balanced",    96,     8),
    ("deep",        72,    16),
    ("very_deep",   48,    32),
]

# 3 primitive-representative envs (1 from each of S, R, Q). These span the
# hypothesized architectural niches without blowing up the sweep size.
# S → locomotion (brax_ant so reward is dense natively, no env_kwargs).
# R → pure retrieval (arm_reach: short horizon, goal memory).
# Q → sequential-integration manipulation (arm_grasp: long-horizon grasp).
DEFAULT_PARETO_ENVS: list[str] = ["brax_ant", "arm_reach", "arm_grasp"]


def _config_path(mixer: str) -> str:
    """Base config: Tier-A default-depth YAML for the mixer.

    We override model.d_model and model.n_layers via dotlist, so the base
    config's depth is irrelevant — any mixer-family YAML works.
    """
    return f"configs/rl-ablations/ant-{mixer}.yaml"


def emit_joblist(
    envs: list[str],
    mixers: list[str],
    allocations: list[tuple[str, int, int]],
    seeds: list[int],
    run_group: str,
    time_limit: str,
    partition: str,
) -> list[str]:
    lines: list[str] = []
    for env in envs:
        for mixer in mixers:
            for label, d_model, n_layers in allocations:
                for seed in seeds:
                    run_name = f"{run_group}-{env}-{mixer}-{label}-s{seed}"
                    save_dir = f"runs/{run_group}/{env}-{mixer}-{label}-s{seed}"
                    sbatch_args = [
                        f"--job-name={run_name}",
                        f"--time={time_limit}",
                        f"--partition={partition}",
                        TEMPLATE,
                        _config_path(mixer),
                        *SHARED_OVERRIDES,
                        *_env_kwargs_overrides(env),
                        f"data.env_name={env}",
                        f"model.d_model={d_model}",
                        f"model.n_layers={n_layers}",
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
        default=REPO_ROOT / "runs/pareto/joblist.txt",
        help="Output joblist file path.",
    )
    parser.add_argument(
        "--envs", nargs="+", default=DEFAULT_PARETO_ENVS,
        help=f"Envs to sweep (default: {DEFAULT_PARETO_ENVS}).",
    )
    parser.add_argument(
        "--mixers", nargs="+", default=list(MIXERS.keys()),
        help="Mixer names (default: all 7).",
    )
    parser.add_argument(
        "--allocations", nargs="+", default=None,
        help=(
            "Allocation labels to include (subset of: "
            f"{[a[0] for a in ALLOCATIONS]}). Default: all 5."
        ),
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
        help="Seeds (default: 5 seeds for Pareto confidence).",
    )
    parser.add_argument(
        "--run-group", type=str, default="pareto",
        help="Prefix for checkpoint dirs and run names.",
    )
    parser.add_argument("--time", type=str, default="1:30:00", help="SLURM --time per job.")
    parser.add_argument("--partition", type=str, default="ailab", help="SLURM --partition.")
    args = parser.parse_args()

    if args.allocations:
        label_set = set(args.allocations)
        allocations = [a for a in ALLOCATIONS if a[0] in label_set]
        missing = label_set - {a[0] for a in ALLOCATIONS}
        if missing:
            raise ValueError(f"unknown allocation labels: {sorted(missing)}")
    else:
        allocations = ALLOCATIONS

    lines = emit_joblist(
        envs=list(args.envs),
        mixers=list(args.mixers),
        allocations=allocations,
        seeds=list(args.seeds),
        run_group=args.run_group,
        time_limit=args.time,
        partition=args.partition,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} jobs to {args.output}")
    print(f"  envs:        {len(args.envs)}  ({', '.join(args.envs)})")
    print(f"  mixers:      {len(args.mixers)}  ({', '.join(args.mixers)})")
    print(f"  allocations: {len(allocations)}  ({', '.join(a[0] for a in allocations)})")
    print(f"  seeds:       {args.seeds}")
    print()
    print(f"Submit with:")
    print(f"  bash scripts/rl/slurm/submit_with_polling.sh {args.output}")


if __name__ == "__main__":
    main()
