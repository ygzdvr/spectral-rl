#!/usr/bin/env python3
"""Sensitivity sweep for the env_spectrum DMDc pipeline.

Sweeps one parameter at a time (others fixed at defaults) and reports whether
the dominant gait-frequency mode persists. This is the small validation
script called for in the user critique:

    "Add a small sensitivity script sweeping K, rank, action_scale_alpha,
     include_bias, and deterministic/stochastic/closed_loop modes, reporting
     whether the top gait frequency persists."

The "gait frequency" check is keyed to humanoid: we expect the trained-policy
spectrum to have a peak somewhere in [1.0, 3.0] Hz. The script reports per
parameter combo: top three positive-frequency eigenvalues (mag, freq_Hz),
whether ANY of them lies in the gait band, plus the conditioning (cond(Ω))
and held-out residual.

Usage:
    python analysis/sensitivity_sweep.py \\
        --env humanoid --backend spring \\
        --policy-checkpoint runs/niche-map/humanoid-stu-d8-s0/step_00000976 \\
        --num-episodes 8 --episode-length 100 --num-parallel 8 \\
        --output /tmp/sensitivity_humanoid.txt

Output format: a plain-text table on stdout AND optionally to ``--output``.
The script does NOT save .npz files for each combo (would be 30+ files); it
only reports the summary metrics that decide whether the gait peak survives.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from env_spectrum import env_spectrum  # noqa: E402


GAIT_BAND_HZ = (1.0, 3.0)  # humanoid prior


def _summarize_spectrum(
    spec: dict, gait_band: tuple[float, float] = GAIT_BAND_HZ
) -> dict:
    """Pull top freqs (by magnitude AND by energy) plus residuals.

    Returns:
        {
            top_freq_mag:     leading positive freq by |λ| (or None),
            top_freq_energy:  leading positive freq by mode_energy_timeseries,
            in_gait_mag:      bool — top |λ| freq in [gait_band] ?
            in_gait_energy:   bool — top energy freq in [gait_band] ?
            holdout_hankel:   holdout_residual_hankel_full (or None),
            holdout_tail:     holdout_residual_next_obs_tail (or None),
            holdout_mode:     which split was used (str),
        }
    """
    eigvals = np.asarray(spec["eigenvalues"])
    mags = np.abs(eigvals)
    freqs = np.asarray(spec["frequencies_hz"])
    # Positive freq band; drop unstable & near-zero magnitudes.
    valid = (freqs > 0.05) & (mags <= 1.05) & (mags > 0.5)

    top_freq_mag = None
    top_freq_energy = None
    in_gait_mag = False
    in_gait_energy = False

    if valid.any():
        mv = mags[valid]
        fv = freqs[valid]
        # By |λ| descending (existing rule).
        i_mag = int(np.argmax(mv))
        top_freq_mag = float(fv[i_mag])
        in_gait_mag = gait_band[0] <= top_freq_mag <= gait_band[1]

        # By time-integrated energy (Patch 5 default).
        if "mode_energy_timeseries" in spec:
            energies = np.asarray(spec["mode_energy_timeseries"])
            ev = energies[valid]
            i_e = int(np.argmax(ev))
            top_freq_energy = float(fv[i_e])
            in_gait_energy = gait_band[0] <= top_freq_energy <= gait_band[1]

    def _as_float(d, key):
        return float(d[key]) if key in d else None

    return {
        "top_freq_mag": top_freq_mag,
        "top_freq_energy": top_freq_energy,
        "in_gait_mag": in_gait_mag,
        "in_gait_energy": in_gait_energy,
        "holdout_hankel": _as_float(spec, "holdout_residual_hankel_full"),
        "holdout_tail": _as_float(spec, "holdout_residual_next_obs_tail"),
        "holdout_mode": (
            str(spec["holdout_mode"]) if "holdout_mode" in spec
            else "n/a"
        ),
    }


def _run_one(
    label: str,
    *,
    env: str,
    backend: Optional[str],
    policy_checkpoint: str,
    num_episodes: int,
    episode_length: int,
    num_parallel: int,
    K: int,
    rank: int,
    action_scale_alpha: float,
    include_bias: bool,
    mode: str,
    action_source: str,
    deterministic_policy: bool,
    holdout_mode: str,
    seed: int,
    log: list[str],
) -> dict:
    """Run a single env_spectrum invocation; return the summary dict."""
    print(f"\n[{label}] running ...", flush=True)
    try:
        spec = env_spectrum(
            env_name=env, mode=mode,
            action_source=action_source,
            policy_checkpoint=(policy_checkpoint if action_source == "policy" else None),
            deterministic_policy=deterministic_policy,
            allow_deterministic_policy_dmdc=True,  # override for sweep
            normalize_actions=True,
            action_scale_alpha=action_scale_alpha,
            include_bias=include_bias,
            holdout_mode=holdout_mode,
            backend=backend,
            num_episodes=num_episodes,
            episode_length=episode_length,
            num_parallel=num_parallel,
            K=K, rank=rank,
            max_snapshots=20_000,
            nperseg=min(32, episode_length // 2),
            env_kwargs=None,
            seed=seed,
            verbose=False,
        )
    except Exception as exc:
        msg = f"  [{label}] FAILED: {type(exc).__name__}: {str(exc)[:120]}"
        print(msg)
        log.append(msg)
        return {
            "label": label, "ok": False, "error": str(exc),
            "top_freq_mag": None, "top_freq_energy": None,
            "in_gait_mag": False, "in_gait_energy": False,
            "holdout_hankel": None, "holdout_tail": None,
            "holdout_mode": "n/a",
            "cond_omega": None,
        }

    summary = _summarize_spectrum(spec)
    cond_omega = float(spec["cond_omega"]) if "cond_omega" in spec else None

    def _fmt_freq(f):
        return "  --  " if f is None else f"{f:6.2f}"

    def _fmt_resid(r):
        return "  --  " if r is None else f"{r:6.3f}"

    line = (
        f"  [{label:24s}] "
        f"top|λ|f={_fmt_freq(summary['top_freq_mag'])}Hz "
        f"({'GAIT' if summary['in_gait_mag'] else '    '}) | "
        f"topEf={_fmt_freq(summary['top_freq_energy'])}Hz "
        f"({'GAIT' if summary['in_gait_energy'] else '    '}) | "
        f"hk={_fmt_resid(summary['holdout_hankel'])} "
        f"tail={_fmt_resid(summary['holdout_tail'])} "
        f"split={summary['holdout_mode']:>14s}"
    )
    if cond_omega is not None:
        line += f"  cond={cond_omega:.1e}"
    print(line)
    log.append(line)
    return {"label": label, "ok": True, "cond_omega": cond_omega, **summary}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True)
    p.add_argument("--backend", default=None)
    p.add_argument("--policy-checkpoint", required=True,
                   help="Path to PPO checkpoint for the closed-loop skill spectrum.")
    p.add_argument("--num-episodes", type=int, default=8)
    p.add_argument("--episode-length", type=int, default=100)
    p.add_argument("--num-parallel", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=None,
                   help="Optional .txt to also save the report to.")
    args = p.parse_args()

    log: list[str] = []
    results: list[dict] = []

    # Defaults held fixed when sweeping a different parameter.
    # holdout_mode='episodes' is the honest default for the paper sweep.
    DEFAULTS = dict(
        K=32, rank=64, action_scale_alpha=1.0, include_bias=False,
        mode="closed_loop_dmd", action_source="policy",
        deterministic_policy=True,
        holdout_mode="episodes",
    )

    def run(label, **overrides):
        cfg = {**DEFAULTS, **overrides}
        return _run_one(
            label,
            env=args.env, backend=args.backend,
            policy_checkpoint=args.policy_checkpoint,
            num_episodes=args.num_episodes,
            episode_length=args.episode_length,
            num_parallel=args.num_parallel,
            seed=args.seed,
            log=log,
            **cfg,
        )

    log.append(f"=== Sensitivity sweep on {args.env} ===")
    log.append(f"defaults: {DEFAULTS}")
    log.append(f"gait band (Hz): {GAIT_BAND_HZ}")
    log.append("")

    log.append("--- Sweep over K (Hankel time-lag) ---")
    for K in [8, 16, 32, 64]:
        results.append(run(f"K={K:>2}", K=K))

    log.append("")
    log.append("--- Sweep over rank ---")
    for rank in [16, 32, 64, 96]:
        results.append(run(f"rank={rank:>3}", rank=rank))

    log.append("")
    log.append("--- Sweep over action_scale_alpha ---")
    for alpha in [0.1, 1.0, 3.0, 10.0]:
        results.append(run(f"alpha={alpha:>4}", action_scale_alpha=alpha))

    log.append("")
    log.append("--- Sweep over include_bias (DMDc only) ---")
    # closed_loop_dmd ignores bias; switch to dmdc for these two:
    results.append(run("dmdc bias=False", mode="dmdc", include_bias=False))
    results.append(run("dmdc bias=True ", mode="dmdc", include_bias=True))

    log.append("")
    log.append("--- Sweep over (mode, action_source, deterministic) ---")
    combos = [
        ("random+dmdc",          dict(mode="dmdc", action_source="random",
                                      deterministic_policy=True)),
        ("policy+det+closed",    dict(mode="closed_loop_dmd",
                                      action_source="policy",
                                      deterministic_policy=True)),
        ("policy+det+dmdc",      dict(mode="dmdc", action_source="policy",
                                      deterministic_policy=True)),
        ("policy+stoch+dmdc",    dict(mode="dmdc", action_source="policy",
                                      deterministic_policy=False)),
        ("policy+stoch+closed",  dict(mode="closed_loop_dmd",
                                      action_source="policy",
                                      deterministic_policy=False)),
    ]
    for label, overrides in combos:
        results.append(run(label, **overrides))

    log.append("")
    log.append("--- Sweep over holdout_mode (split honesty) ---")
    for split in ("random_pairs", "episodes", "contiguous_blocks"):
        results.append(run(f"split={split}", holdout_mode=split))

    # Summary at the end.
    log.append("")
    log.append("=== SUMMARY (gait peak persistence under episode-heldout) ===")
    n_ok = sum(1 for r in results if r["ok"])
    n_gait_mag = sum(1 for r in results if r["ok"] and r["in_gait_mag"])
    n_gait_energy = sum(
        1 for r in results if r["ok"] and r["in_gait_energy"]
    )
    log.append(f"runs OK: {n_ok}/{len(results)}")
    log.append(
        f"top |λ| freq in gait band {GAIT_BAND_HZ}: "
        f"{n_gait_mag}/{n_ok}"
    )
    log.append(
        f"top energy freq in gait band {GAIT_BAND_HZ}: "
        f"{n_gait_energy}/{n_ok}"
    )

    # Per-statistic for the freq itself, when in-band.
    gait_mag_freqs = [
        r["top_freq_mag"] for r in results
        if r["ok"] and r["in_gait_mag"] and r["top_freq_mag"] is not None
    ]
    gait_energy_freqs = [
        r["top_freq_energy"] for r in results
        if r["ok"] and r["in_gait_energy"] and r["top_freq_energy"] is not None
    ]
    if gait_mag_freqs:
        log.append(
            f"  by |λ|:    mean={np.mean(gait_mag_freqs):.2f} Hz "
            f"min={min(gait_mag_freqs):.2f} max={max(gait_mag_freqs):.2f} "
            f"std={np.std(gait_mag_freqs):.2f}"
        )
    if gait_energy_freqs:
        log.append(
            f"  by energy: mean={np.mean(gait_energy_freqs):.2f} Hz "
            f"min={min(gait_energy_freqs):.2f} "
            f"max={max(gait_energy_freqs):.2f} "
            f"std={np.std(gait_energy_freqs):.2f}"
        )

    # Episode-heldout-specific check: across only those configs whose
    # split was 'episodes' (which is the default when not overridden in
    # the splits sub-sweep), did the gait peak persist?
    ep_only = [r for r in results if r["ok"] and r["holdout_mode"] == "episodes"]
    if ep_only:
        n_ep_persist = sum(1 for r in ep_only if r["in_gait_energy"])
        log.append(
            f"\nGait-peak persistence under EPISODE-heldout splits: "
            f"{n_ep_persist}/{len(ep_only)} runs had a top energy-weighted "
            f"frequency in {GAIT_BAND_HZ} Hz."
        )

    print("\n".join(log[-12:]))

    if args.output is not None:
        args.output.write_text("\n".join(log) + "\n")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
