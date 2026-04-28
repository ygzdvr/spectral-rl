#!/usr/bin/env python3
"""Emit a joblist for the critical-depth sweep (H5c, PLAN §6.5).

For each mixer family, locate the environment-specific depth threshold at
which performance jumps qualitatively (Wang et al. 2025's critical-depth
observation extended to mixer families). H5c prediction: STU's critical depth
on S-envs is smaller than attention's; attention's critical depth on R-envs is
smaller than STU's.

Grid per PLAN §6.5:
  - 5 depths: n_layers ∈ {2, 4, 8, 16, 32} along the iso-param contour.
  - 7 mixers.
  - 3 primitive-representative envs (S: brax_ant, R: arm_reach, Q: arm_grasp).
  - 3 seeds (vs. 5 for H5a Pareto — critical-depth is qualitative, needs
    fewer seeds to locate the jump).
  - Seeds default to 5, 6, 7 so this joblist is disjoint from the H5a sweep
    (which uses seeds 0-4) and the two can be combined for a 5+3=8-seed
    analysis at overlapping cells.

Total: 5 depths × 7 mixers × 3 envs × 3 seeds = 315 jobs.

Usage:
    python scripts/rl/run_critical_depth.py --output runs/critical-depth/joblist.txt
    bash scripts/rl/slurm/submit_with_polling.sh runs/critical-depth/joblist.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from make_configs import MIXERS
from run_niche_map import SHARED_OVERRIDES, _env_kwargs_overrides
from run_width_depth_pareto import ALLOCATIONS, DEFAULT_PARETO_ENVS


REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = "scripts/rl/slurm/train_ppo.sbatch"

# Reuse the H5a iso-param grid — same (d_model, n_layers) table, different
# axis interpretation (here n_layers is the independent variable, d_model
# follows to hold params roughly constant).
# Keyed by n_layers for readability.
DEPTH_TO_D_MODEL: dict[int, int] = {n_layers: d_model for _, d_model, n_layers in ALLOCATIONS}


def _config_path(mixer: str) -> str:
    return f"configs/rl-ablations/ant-{mixer}.yaml"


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
            for n_layers in depths:
                d_model = DEPTH_TO_D_MODEL[n_layers]
                for seed in seeds:
                    run_name = f"{run_group}-{env}-{mixer}-d{n_layers}-s{seed}"
                    save_dir = f"runs/{run_group}/{env}-{mixer}-d{n_layers}-s{seed}"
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
        default=REPO_ROOT / "runs/critical-depth/joblist.txt",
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
        "--depths", nargs="+", type=int,
        default=sorted(DEPTH_TO_D_MODEL.keys()),
        help=(
            "n_layers values (default: 2, 4, 8, 16, 32 iso-param grid). "
            "Any depth passed must have a calibrated d_model in "
            "run_width_depth_pareto.ALLOCATIONS."
        ),
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[5, 6, 7],
        help="Seeds (default: 5,6,7 — disjoint from H5a's 0-4).",
    )
    parser.add_argument(
        "--run-group", type=str, default="critical-depth",
        help="Prefix for checkpoint dirs and run names.",
    )
    parser.add_argument("--time", type=str, default="1:30:00", help="SLURM --time per job.")
    parser.add_argument("--partition", type=str, default="ailab", help="SLURM --partition.")
    args = parser.parse_args()

    missing = [d for d in args.depths if d not in DEPTH_TO_D_MODEL]
    if missing:
        supported = sorted(DEPTH_TO_D_MODEL.keys())
        raise ValueError(
            f"depths {missing} have no calibrated d_model. "
            f"Supported: {supported}. Add an entry to ALLOCATIONS "
            f"in run_width_depth_pareto.py first."
        )

    lines = emit_joblist(
        envs=list(args.envs),
        mixers=list(args.mixers),
        depths=sorted(args.depths),
        seeds=list(args.seeds),
        run_group=args.run_group,
        time_limit=args.time,
        partition=args.partition,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} jobs to {args.output}")
    print(f"  envs:   {len(args.envs)}  ({', '.join(args.envs)})")
    print(f"  mixers: {len(args.mixers)}  ({', '.join(args.mixers)})")
    print(f"  depths: {args.depths}  (d_model: {[DEPTH_TO_D_MODEL[d] for d in args.depths]})")
    print(f"  seeds:  {args.seeds}")
    print()
    print(f"Submit with:")
    print(f"  bash scripts/rl/slurm/submit_with_polling.sh {args.output}")


if __name__ == "__main__":
    main()
