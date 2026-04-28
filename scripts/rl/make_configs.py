#!/usr/bin/env python3
"""Generate RL ablation configs for the niche-map and scaling sweeps.

Produces ``configs/rl-ablations/{env}-{mixer}[-tierb].yaml`` YAMLs, one per
(env, mixer, tier) combination. Seeds are passed as CLI overrides at launch
time, not baked into config names.

The ``d_model`` values per mixer are hand-tuned to hit the target parameter
budgets called out in PLAN §5.3:
  * Tier-A (~500K actor + ~500K critic) for the main niche-map sweep.
  * Tier-B (~5M each) for the scaling appendix.

To verify / adjust the tables, run::

    uv run --extra rl python scripts/rl/count_params.py \\
        configs/rl-ablations/ant-attn.yaml --target 1000000

Usage::

    # Tier-A, all 18 envs x 7 mixers = 126 configs
    uv run python scripts/rl/make_configs.py

    # Tier-B scaling appendix, selected envs/mixers
    uv run python scripts/rl/make_configs.py --tier b --envs ant humanoid arm_grasp \\
        --mixers attn stu mamba

    # Include the 5 held-out compound envs too (23 x 7 = 161 configs)
    uv run python scripts/rl/make_configs.py --include-held-out

See PLAN §4, §5.3, §6.1.
"""
from __future__ import annotations

import argparse
from pathlib import Path


# ---------------------------------------------------------------------------
# Env catalogue (PLAN §4)
# ---------------------------------------------------------------------------

# Primitive taxonomy: S = spectral/periodic, R = retrieval, Q = sequential state.
ENV_CATEGORIES: dict[str, list[str]] = {
    "S":   ["ant", "cheetah", "humanoid"],
    "R":   ["arm_reach", "reacher", "simple_u_maze"],
    "Q":   ["arm_grasp", "pusher_easy"],
    "SR":  ["ant_u_maze", "ant_big_maze", "humanoid_u_maze"],
    "RQ":  ["arm_push_easy", "arm_push_hard", "arm_binpick_easy", "pusher_hard"],
    "SRQ": ["ant_push", "ant_ball_big_maze", "arm_binpick_hard"],
}

ALL_ENVS: list[str] = [e for envs in ENV_CATEGORIES.values() for e in envs]

HELD_OUT_ENVS: list[str] = [
    "ant_hardest_maze",
    "humanoid_big_maze",
    "humanoid_hardest_maze",
    "ant_ball",
    "pusher2",
]

# Preferred Brax backend per env (omitted => env's default).
ENV_BACKEND: dict[str, str] = {
    # MJX-only manipulation + ant_push (hardcoded in JaxGCRL).
    "ant_push": "mjx",
    "arm_reach": "mjx",
    "arm_grasp": "mjx",
    "arm_push_easy": "mjx",
    "arm_push_hard": "mjx",
    "arm_binpick_easy": "mjx",
    "arm_binpick_hard": "mjx",
    # ``generalized`` is JaxGCRL's default for these.
    "reacher": "generalized",
    "pusher_easy": "generalized",
    "pusher_hard": "generalized",
    "pusher2": "generalized",
}


# ---------------------------------------------------------------------------
# Mixer families (PLAN §2)
# ---------------------------------------------------------------------------

MIXERS: dict[str, dict] = {
    "attn":           dict(block_type="attn",           attn_ratio=None, stu_ratio=None, mamba_ratio=None),
    "stu":            dict(block_type="stu",            attn_ratio=None, stu_ratio=None, mamba_ratio=None),
    "mamba":          dict(block_type="mamba",          attn_ratio=None, stu_ratio=None, mamba_ratio=None),
    "attn_stu":       dict(block_type="attn_stu",       attn_ratio=6.0,  stu_ratio=6.0,  mamba_ratio=None),
    "attn_mamba":     dict(block_type="attn_mamba",     attn_ratio=6.0,  stu_ratio=None, mamba_ratio=6.0),
    "stu_mamba":      dict(block_type="stu_mamba",      attn_ratio=None, stu_ratio=6.0,  mamba_ratio=6.0),
    "attn_stu_mamba": dict(block_type="attn_stu_mamba", attn_ratio=4.0,  stu_ratio=4.0,  mamba_ratio=4.0),
}


# ---------------------------------------------------------------------------
# Parameter-matched d_model per mixer.
# Empirically calibrated: each mixer's actor+critic lands within ±10 % of the
# tier target. Re-verify with scripts/rl/count_params.py if constraints change.
# ---------------------------------------------------------------------------

# Tier-A: ~500K actor + ~500K critic, n_heads=4, mlp_ratio=4.
# d_model is calibrated PER DEPTH so each (mixer, n_layers) cell lands near the
# 500K target. Re-verify with scripts/rl/count_params.py if arch constraints
# change. Mamba-family mixers require d_model % 8 == 0 (mamba_headdim=16,
# mamba_expand=2 → nheads = d_model/8); hence some mamba-family outliers land
# at -10% to -15% — these are the closest integers under the divisibility
# constraint.
#
# Calibrated 2026-04-19 on Ant obs=31, action=8, K=32 history.
TIER_A_D_MODEL_BY_DEPTH: dict[int, dict[str, int]] = {
    # n_layers = 4 (all within ±11 %)
    4: {
        "attn":            88,  # actor=503K (+0.7%)
        "stu":             92,  # actor=488K (-2.4%)
        "mamba":           80,  # actor=519K (+3.7%)
        "attn_stu":        84,  # actor=521K (+4.2%)
        "attn_mamba":      72,  # actor=508K (+1.6%)
        "stu_mamba":       72,  # actor=471K (-5.7%)
        "attn_stu_mamba":  72,  # actor=554K (+10.8%)
    },
    # n_layers = 8  ← default Tier-A (past critical depth for most envs)
    8: {
        "attn":            64,  # actor=530K (+6.1%)
        "stu":             64,  # actor=473K (-5.4%)
        "mamba":           56,  # actor=528K (+5.6%)
        "attn_stu":        60,  # actor=532K (+6.4%)
        "attn_mamba":      48,  # actor=471K (-5.7%)
        "stu_mamba":       48,  # actor=441K (-11.9%)  -- d%8=0 constraint
        "attn_stu_mamba":  48,  # actor=514K (+2.9%)
    },
    # n_layers = 16 (scaling-high end; mamba-family outliers due to d%8=0)
    16: {
        "attn":            44,  # actor=501K (+0.1%)
        "stu":             48,  # actor=534K (+6.8%)
        "mamba":           40,  # actor=569K (+13.7%)
        "attn_stu":        40,  # actor=476K (-4.9%)
        "attn_mamba":      32,  # actor=448K (-10.4%)
        "stu_mamba":       32,  # actor=424K (-15.3%)
        "attn_stu_mamba":  32,  # actor=489K (-2.2%)
    },
}
TIER_A_DEFAULT_DEPTH = 8
TIER_A_N_HEADS = 4

# Tier-B: ~5M actor + ~5M critic. n_layers=4, n_heads=8.
# Measured totals:
#   attn d=288         -> 8.4M  (-15.7%)   [at n_heads=8 this rises to ~10M]
#   stu  d=288         -> 9.4M  (- 6.3%)
#   mamba d=240        -> 9.0M  (-10%)
#   attn_stu d=256     -> 9.5M  (- 4.9%)
#   attn_mamba d=216   -> 9.7M  (- 3.1%)
#   stu_mamba d=224    -> 9.6M  (- 4.1%)
#   attn_stu_mamba d=216-> ~10.0M
TIER_B_D_MODEL: dict[str, int] = {
    "attn":            288,
    "stu":             288,
    "mamba":           240,
    "attn_stu":        256,
    "attn_mamba":      216,
    "stu_mamba":       224,
    "attn_stu_mamba":  216,
}
TIER_B_N_LAYERS = 4
TIER_B_N_HEADS = 8


# ---------------------------------------------------------------------------
# YAML template
# ---------------------------------------------------------------------------

TEMPLATE = """\
# Auto-generated by scripts/rl/make_configs.py
# env={env}, mixer={mixer}, tier={tier}
run_name: rl-{env}-{mixer}-{tier}
seed: 0
total_env_steps: {total_env_steps}
log_every: 10
compute_dtype: bf16
param_dtype: fp32
optimizer_dtype: fp32

model:
  vocab_size: 1
  d_model: {d_model}
  n_layers: {n_layers}
  n_heads: {n_heads}
  max_sequence_length: 32
  mlp_ratio: 4.0
  activation: swiglu
  block_type: {block_type}{ratios}
  rope: false
  alibi: false
  sliding_window: null
  attention_dropout: 0.0
  residual_dropout: 0.0
  embedding_dropout: 0.0
  tie_embeddings: false
  rms_norm_eps: 1.0e-6
  use_bias: false
  compute_dtype: bf16
  stu_num_eigh: 16
  stu_use_hankel_L: false
  stu_use_approx: true
  mamba_d_state: 64
  mamba_expand: 2
  mamba_d_conv: 4
  mamba_headdim: 16
  mamba_chunk_size: 32
  mamba_version: 2
  moe_num_experts: 1

optimizer:
  optimizer_type: adamw
  learning_rate: 3.0e-4
  weight_decay: 0.0
  beta1: 0.9
  beta2: 0.999
  eps: 1.0e-5
  max_grad_norm: 0.5

scheduler:
  scheduler_type: linear
  warmup_steps: 1
  min_lr_ratio: 0.0333

ppo:
  rollout_len: 128
  num_minibatches: 8
  k_epochs: 4
  clip_epsilon: 0.2
  value_clip_epsilon: 0.2
  value_coef: 0.5
  entropy_coef: 0.01
  entropy_coef_end: 0.001
  gae_lambda: 0.95
  gamma: 0.99
  target_kl: 0.015
  max_grad_norm: 0.5
  state_dependent_log_std: true
  action_squash: true
  normalize_advantages: true

data:
  env_name: {env}
  backend: {backend}
  num_envs: 1024
  history_len: 32
  episode_length: 1001
  action_repeat: 1
  normalize_obs: true
  obs_clip: 10.0
  reward_scaling: 1.0

checkpoint:
  save_dir: ./runs/rl-tier{tier}/{env}-{mixer}
  save_every: 10
  keep_last: 2

partition:
  mesh_shape: [1, 1]
  axis_names: [data, model]

eval:
  eval_every_env_steps: 1000000
  num_eval_episodes: 32
  deterministic_eval: true

wandb:
  enabled: false
  mode: online
  project: stj-rl-compositional
  tags: [{env}, {mixer}, niche-map, tier-{tier}]
"""


def _ratio_lines(mixer_cfg: dict) -> str:
    """Emit attn_ratio/stu_ratio/mamba_ratio lines only when non-None."""
    out = []
    for key in ("attn_ratio", "stu_ratio", "mamba_ratio"):
        v = mixer_cfg.get(key)
        if v is not None:
            out.append(f"\n  {key}: {v}")
    return "".join(out)


def _render(
    *,
    env: str,
    mixer: str,
    tier: str,
    d_model: int,
    n_layers: int,
    n_heads: int,
    total_env_steps: int,
) -> str:
    mixer_cfg = MIXERS[mixer]
    backend = ENV_BACKEND.get(env, "null")
    return TEMPLATE.format(
        env=env,
        mixer=mixer,
        tier=tier,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        block_type=mixer_cfg["block_type"],
        ratios=_ratio_lines(mixer_cfg),
        backend=backend,
        total_env_steps=total_env_steps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RL ablation YAMLs.")
    parser.add_argument(
        "--output-dir", type=str, default="configs/rl-ablations",
        help="Destination directory for generated YAMLs.",
    )
    parser.add_argument(
        "--tier", choices=["a", "b"], default="a",
        help="Parameter budget tier (Tier-A ~1M total, Tier-B ~10M total).",
    )
    parser.add_argument(
        "--envs", nargs="+", default=None,
        help="Subset of envs to generate; default = all 18 main-sweep envs.",
    )
    parser.add_argument(
        "--mixers", nargs="+", default=list(MIXERS.keys()),
        help="Subset of mixers; default = all 7.",
    )
    parser.add_argument(
        "--total-env-steps", type=int, default=100_000_000,
        help="Env-steps per run (100M per PLAN §6.1).",
    )
    parser.add_argument(
        "--compound-env-steps", type=int, default=200_000_000,
        help="Env-steps for SRQ triple-compound envs (longer budget per PLAN §6.1).",
    )
    parser.add_argument(
        "--include-held-out", action="store_true",
        help="Also emit configs for the 5 held-out compound envs.",
    )
    parser.add_argument(
        "--depth", type=int, default=None,
        help=(
            "Tier-A only: n_layers ∈ {4, 8, 16}. Defaults to "
            f"{TIER_A_DEFAULT_DEPTH} (past critical depth for most envs at "
            "Wang et al. 2025 thresholds). Ignored for tier='b'."
        ),
    )
    args = parser.parse_args()

    envs = args.envs or ALL_ENVS[:]
    if args.include_held_out:
        envs = envs + [e for e in HELD_OUT_ENVS if e not in envs]

    if args.tier == "a":
        depth = args.depth if args.depth is not None else TIER_A_DEFAULT_DEPTH
        if depth not in TIER_A_D_MODEL_BY_DEPTH:
            supported = sorted(TIER_A_D_MODEL_BY_DEPTH.keys())
            raise ValueError(
                f"--depth={depth} not in calibrated set {supported}. "
                f"Re-run scripts/rl/count_params.py to calibrate a new depth."
            )
        d_table = TIER_A_D_MODEL_BY_DEPTH[depth]
        n_layers = depth
        n_heads = TIER_A_N_HEADS
    else:
        d_table = TIER_B_D_MODEL
        n_layers = TIER_B_N_LAYERS
        n_heads = TIER_B_N_HEADS

    srq_envs = set(ENV_CATEGORIES["SRQ"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    count = 0
    for env in envs:
        steps = args.compound_env_steps if env in srq_envs else args.total_env_steps
        for mixer in args.mixers:
            if mixer not in MIXERS:
                print(f"  skip unknown mixer: {mixer}")
                continue
            content = _render(
                env=env,
                mixer=mixer,
                tier=args.tier,
                d_model=d_table[mixer],
                n_layers=n_layers,
                n_heads=n_heads,
                total_env_steps=steps,
            )
            # Filename scheme:
            #   Tier-A, default depth (8): {env}-{mixer}.yaml
            #   Tier-A, other depth:       {env}-{mixer}-d{N}.yaml
            #   Tier-B:                    {env}-{mixer}-tierb.yaml
            if args.tier == "a":
                depth_suffix = "" if n_layers == TIER_A_DEFAULT_DEPTH else f"-d{n_layers}"
            else:
                depth_suffix = ""
            suffix = depth_suffix if args.tier == "a" else "-tierb"
            path = out / f"{env}-{mixer}{suffix}.yaml"
            path.write_text(content)
            count += 1
    print(f"Wrote {count} configs to {out}/")


if __name__ == "__main__":
    main()
