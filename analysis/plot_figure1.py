#!/usr/bin/env python3
"""ROADMAP Figure 1 — three spectra per env, three primitive niches.

Layout: one row per env, three columns:

    col 0:  ρ_random       (DMDc spectrum from uniform-action rollouts)
    col 1:  ρ_trained      (DMDc spectrum from trained-policy rollouts)
    col 2:  ρ_skill        ρ_trained − ρ_random (signed difference)

Color:
    - ρ_random / ρ_trained:  sequential (viridis), shared vmax within a row.
    - ρ_skill:                diverging (RdBu_r), symmetric ±vmax.

Axes:
    - y: |λ|  (DMD eigenvalue magnitude), 0 → r_max (1.2 by default).
    - x: ω/(2π·dt) in Hz, signed (negative ω is the conjugate half).

Inputs are npz files produced by analysis/env_spectrum.py with fields
``spectral_density_rw`` (shape n_r × n_omega, normalized to sum=1),
``spectral_density_r_edges`` (n_r+1), ``spectral_density_omega_edges``
(n_omega+1, in Hz), and scalars ``dt``, ``mode``, ``action_source``,
``env_name``.

ρ_trained MUST come from a DMDc spectrum (mode='dmdc') on trained-policy
rollouts — NOT a closed-loop M operator (mode='closed_loop_dmd'). The
script hard-fails if mode/action-source don't match expected (`dmdc` +
`random` for col 0, `dmdc` + `policy` for col 1).

Usage:
    python analysis/plot_figure1.py \\
        --row "Humanoid (locomotion)" \\
            data/spectra/humanoid_random.npz \\
            data/spectra/humanoid_policy_stoch.npz \\
        [--row "Ant U-Maze (navigation)" ...] \\
        [--row "Arm Grasp (manipulation)" ...] \\
        --output figures/fig1_v0.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_density(path: Path) -> dict:
    """Load + validate one spectrum npz."""
    d = np.load(path, allow_pickle=True)
    required = (
        "spectral_density_rw",
        "spectral_density_r_edges",
        "spectral_density_omega_edges",
        "mode",
        "action_source",
        "env_name",
        "dt",
    )
    for k in required:
        if k not in d.files:
            raise KeyError(f"{path}: missing required field {k!r}. "
                           f"Got: {sorted(d.files)}")
    rho = np.asarray(d["spectral_density_rw"])
    r_edges = np.asarray(d["spectral_density_r_edges"])
    omega_edges = np.asarray(d["spectral_density_omega_edges"])
    if rho.ndim != 2:
        raise ValueError(f"{path}: spectral_density_rw must be 2-D")
    if rho.shape[0] + 1 != len(r_edges):
        raise ValueError(f"{path}: r_edges length mismatch")
    if rho.shape[1] + 1 != len(omega_edges):
        raise ValueError(f"{path}: omega_edges length mismatch")
    return {
        "rho": rho,
        "r_edges": r_edges,
        "omega_edges": omega_edges,
        "mode": str(d["mode"]),
        "action_source": str(d["action_source"]),
        "env_name": str(d["env_name"]),
        "dt": float(d["dt"]),
        "path": str(path),
    }


def _validate_pair(rand: dict, trained: dict, label: str) -> None:
    """Make sure (random, trained) form a comparable pair for ρ_skill."""
    if rand["mode"] != "dmdc":
        raise ValueError(
            f"[{label}] random spectrum must be mode='dmdc'; got "
            f"{rand['mode']!r} from {rand['path']}"
        )
    if trained["mode"] != "dmdc":
        raise ValueError(
            f"[{label}] trained spectrum must be mode='dmdc' for ρ_trained "
            f"per ROADMAP §5.2; got {trained['mode']!r} from "
            f"{trained['path']}. (closed_loop_dmd is a different operator.)"
        )
    if rand["action_source"] != "random":
        raise ValueError(
            f"[{label}] random spectrum must have action_source='random'; "
            f"got {rand['action_source']!r}"
        )
    if trained["action_source"] != "policy":
        raise ValueError(
            f"[{label}] trained spectrum must have action_source='policy'; "
            f"got {trained['action_source']!r}"
        )
    if rand["env_name"] != trained["env_name"]:
        raise ValueError(
            f"[{label}] env mismatch: random={rand['env_name']!r} "
            f"trained={trained['env_name']!r}"
        )
    if abs(rand["dt"] - trained["dt"]) > 1e-9:
        raise ValueError(f"[{label}] dt mismatch")
    if not np.array_equal(rand["r_edges"], trained["r_edges"]):
        raise ValueError(f"[{label}] r_edges differ between random and trained")
    if not np.array_equal(rand["omega_edges"], trained["omega_edges"]):
        raise ValueError(f"[{label}] omega_edges differ between random and trained")
    if not np.isclose(rand["rho"].sum(), 1.0, atol=1e-3):
        raise ValueError(
            f"[{label}] random ρ does not sum to 1: {rand['rho'].sum():.6f}"
        )
    if not np.isclose(trained["rho"].sum(), 1.0, atol=1e-3):
        raise ValueError(
            f"[{label}] trained ρ does not sum to 1: {trained['rho'].sum():.6f}"
        )


def _draw_panel(
    ax, rho, r_edges, omega_edges, *,
    title: str, kind: str, vmin: float, vmax: float,
    show_ylabel: bool, gamma: float = 0.5,
) -> object:
    """One panel. kind ∈ {'density', 'skill'}.

    gamma applies a PowerNorm to the colormap so low-density structure
    is visible alongside the dominant bin (typical density mass is
    concentrated in 1–2 of ~800 cells). gamma=0.5 ≈ sqrt; gamma=0.3
    compresses more aggressively. For 'skill' (signed), gamma is applied
    symmetrically via SymmetricPowerNorm-equivalent (sign-preserving).
    """
    import matplotlib.colors as mcolors
    cmap = "viridis" if kind == "density" else "RdBu_r"
    if kind == "density":
        norm = mcolors.PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
    else:
        # Sign-preserving power compression for diverging data.
        sgn = np.sign(rho)
        compressed = sgn * (np.abs(rho) ** gamma)
        cap = max(abs(vmin), abs(vmax)) ** gamma
        rho = compressed
        vmin, vmax = -cap, +cap
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    pcm = ax.pcolormesh(
        omega_edges, r_edges, rho,
        cmap=cmap, norm=norm, shading="flat",
    )
    ax.axhline(1.0, color="white" if kind == "density" else "black",
               lw=0.7, ls="--", alpha=0.6)
    ax.axvline(0.0, color="white" if kind == "density" else "black",
               lw=0.4, ls=":", alpha=0.4)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("freq (Hz)", fontsize=8)
    if show_ylabel:
        ax.set_ylabel("|λ|", fontsize=8)
    ax.tick_params(labelsize=7)
    return pcm


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--row", action="append", nargs=3, metavar=("LABEL", "RANDOM_NPZ", "TRAINED_NPZ"),
        required=True,
        help="Add one row to the figure. LABEL is shown on the y-axis; "
             "RANDOM_NPZ is the ρ_random source; TRAINED_NPZ is ρ_trained. "
             "Repeat for multiple envs (rows).",
    )
    p.add_argument("--output", type=Path, required=True,
                   help="Output image path (e.g. figures/fig1.png).")
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--gamma", type=float, default=0.5,
                   help="PowerNorm exponent for colormap (compression). "
                        "0.5 = sqrt; 0.3 = stronger compression of high "
                        "values to expose low-density structure. 1.0 = "
                        "linear.")
    p.add_argument("--no-validate", action="store_true",
                   help="Skip mode/action_source/sum validation (debug only).")
    args = p.parse_args()

    rows = []
    for label, rand_path, trained_path in args.row:
        rand = _load_density(Path(rand_path))
        trained = _load_density(Path(trained_path))
        if not args.no_validate:
            _validate_pair(rand, trained, label)
        skill = trained["rho"] - rand["rho"]
        rows.append({
            "label": label,
            "random": rand, "trained": trained, "skill": skill,
        })

    n_rows = len(rows)
    # Wider figure + extra horizontal space for the row label and colorbars.
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(13, 3.4 * n_rows + 0.8),
        squeeze=False, gridspec_kw={"left": 0.08, "right": 0.91,
                                     "top": 0.88, "bottom": 0.10,
                                     "wspace": 0.32,
                                     "hspace": 0.45 if n_rows > 1 else 0.0},
    )

    for i, row in enumerate(rows):
        rand = row["random"]
        trained = row["trained"]
        skill = row["skill"]
        vmax_density = max(rand["rho"].max(), trained["rho"].max())
        vmax_skill = float(np.abs(skill).max())

        pcm0 = _draw_panel(
            axes[i, 0], rand["rho"],
            rand["r_edges"], rand["omega_edges"],
            title=f"ρ_random  ({rand['env_name']})",
            kind="density", vmin=0.0, vmax=vmax_density,
            show_ylabel=True, gamma=args.gamma,
        )
        pcm1 = _draw_panel(
            axes[i, 1], trained["rho"],
            trained["r_edges"], trained["omega_edges"],
            title=f"ρ_trained  ({trained['env_name']})",
            kind="density", vmin=0.0, vmax=vmax_density,
            show_ylabel=False, gamma=args.gamma,
        )
        pcm2 = _draw_panel(
            axes[i, 2], skill,
            rand["r_edges"], rand["omega_edges"],
            title="ρ_skill = ρ_trained − ρ_random",
            kind="skill", vmin=-vmax_skill, vmax=+vmax_skill,
            show_ylabel=False, gamma=args.gamma,
        )

        # Row label as the leftmost ylabel "above" the y-axis label.
        axes[i, 0].annotate(
            row["label"], xy=(-0.22, 0.5), xycoords="axes fraction",
            rotation=90, ha="center", va="center",
            fontsize=11, fontweight="bold",
        )
        # Compact colorbars to the right of each panel.
        for ax_, pcm_, lbl_ in (
            (axes[i, 0], pcm0, "density"),
            (axes[i, 1], pcm1, "density"),
            (axes[i, 2], pcm2, "Δ density"),
        ):
            cbar = fig.colorbar(pcm_, ax=ax_, shrink=0.85, fraction=0.046,
                                 pad=0.03)
            cbar.set_label(lbl_, fontsize=7)
            cbar.ax.tick_params(labelsize=6)

    fig.suptitle(
        f"Figure 1 — Three spectra per env  "
        f"(DMDc; γ={args.gamma:.2f} colormap compression)",
        fontsize=12, y=0.965,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.output}  ({n_rows} row{'s' if n_rows != 1 else ''})")


if __name__ == "__main__":
    main()
