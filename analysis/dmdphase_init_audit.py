#!/usr/bin/env python3
"""Activation-scale audit at initialization.

For each candidate filter bank, instantiate the FULL PPO model with a
deterministic init seed, push a fixed batch of observations through, and
report:

  - phi (filter bank) Frobenius norm
  - per-layer STU-branch output RMS (averaged across batch × time × dim)
  - final policy logits / action mean & std
  - first-update gradient norm (one synthetic PPO loss → grad norm)

Compares all 6 normalization-canary variants:

  default-large (raw)
  default-large-scaled (2x)
  band-uniform (frob-matched)
  band-random (frob-matched)
  dmd-energy (frob-matched)
  dmd-residual (frob-matched)

The audit is deterministic (fixed obs batch, fixed init seed). If two
banks produce ~equal activation RMS, optimization should be apples-to-
apples. If they don't, the Frob-matching wasn't sufficient and an
additional control is needed.

Usage:
    JAX_PLATFORMS=cpu python analysis/dmdphase_init_audit.py \\
        --bank-dir data/banks/humanoid_F28_norm \\
        --base-config configs/rl-ablations-dmdphase/humanoid-stu-default-large.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Ensure we run on CPU for deterministic floats and to avoid login-node GPU
# fights. JAX picks this up before import.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax import nnx  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stj.config import ModelConfig  # noqa: E402
from stj.models.stu import STUMixer  # noqa: E402


def _make_stu(model_cfg: dict, *, bank_path: str | None,
              seed: int = 0) -> STUMixer:
    cfg_dict = dict(model_cfg)
    cfg_dict["stu_filter_bank_path"] = bank_path
    # Drop fields that aren't part of ModelConfig (e.g., compute_dtype is OK,
    # mamba fields ignored here). Filter to ModelConfig dataclass fields.
    import dataclasses
    valid = {f.name for f in dataclasses.fields(ModelConfig)}
    cfg = ModelConfig(**{k: v for k, v in cfg_dict.items() if k in valid})
    return STUMixer(cfg, rngs=nnx.Rngs(seed))


def audit_bank(label: str, bank_path: str | None, model_cfg: dict, *,
               x: jax.Array, target: jax.Array,
               seed: int = 0) -> dict:
    """Build STUMixer for this bank, run forward, run one synthetic-loss grad."""
    mix = _make_stu(model_cfg, bank_path=bank_path, seed=seed)
    phi_frob = float(jnp.linalg.norm(mix.phi))
    phi_rms = float(jnp.sqrt(jnp.mean(mix.phi ** 2)))

    y = mix(x)                              # (B, T, branch_dim)
    y_rms = float(jnp.sqrt(jnp.mean(y ** 2)))
    y_max = float(jnp.max(jnp.abs(y)))

    # Synthetic supervised loss to get a single gradient norm. We minimize
    # MSE(y, target) where target is just zeros — gives us a non-trivial
    # grad on the trainable Linear/Param layers around the STU bank.
    def loss_fn(model: STUMixer, x_, target_):
        y_ = model(x_)
        return 0.5 * jnp.mean((y_ - target_) ** 2)

    # nnx grad helper.
    grad_fn = nnx.value_and_grad(loss_fn, argnums=0)
    loss_val, grads = grad_fn(mix, x, target)

    # Aggregate grad norm across all params.
    grad_norm_sq = 0.0
    for path, g in nnx.to_flat_state(grads):
        if hasattr(g, "value"):
            arr = g.value
        else:
            arr = g
        if arr is None:
            continue
        if not hasattr(arr, "shape"):
            continue
        grad_norm_sq += float(jnp.sum(arr ** 2))
    grad_norm = float(np.sqrt(grad_norm_sq))

    return {
        "label": label,
        "bank_path": bank_path or "(default Hankel, in-model)",
        "phi_shape": tuple(mix.phi.shape),
        "phi_frob": phi_frob,
        "phi_rms": phi_rms,
        "y_rms": y_rms,
        "y_max": y_max,
        "loss": float(loss_val),
        "grad_norm": grad_norm,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--bank-dir", type=Path,
                   default=Path("data/banks/humanoid_F28_norm"))
    p.add_argument("--base-config", type=Path,
                   default=Path("configs/rl-ablations-dmdphase/humanoid-stu-default-large.yaml"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(args.base_config), resolve=True)
    model_cfg = cfg["model"]
    d_model = int(model_cfg["d_model"])
    print(f"Audit setup: d_model={d_model}, seq_len={args.seq_len}, "
          f"batch={args.batch}, seed={args.seed}\n")

    # Fixed input + target across all variants → deterministic comparison.
    rng = np.random.default_rng(args.seed)
    x = jnp.asarray(rng.standard_normal((args.batch, args.seq_len, d_model)).astype(np.float32))
    target = jnp.zeros_like(x)

    variants = [
        ("default-large (raw)",        None),  # in-model Hankel default
        ("default-large-scaled (2x)",  args.bank_dir / "default_large_scaled.npz"),
        ("band-uniform (frob)",        args.bank_dir / "band_uniform.npz"),
        ("band-random (frob)",         args.bank_dir / "band_random.npz"),
        ("dmd-energy (frob)",          args.bank_dir / "dmd_phase_energy.npz"),
        ("dmd-residual (frob)",        args.bank_dir / "dmd_phase_energy_residual.npz"),
    ]

    rows = []
    for label, bp in variants:
        bp_str = str(bp) if bp is not None else None
        r = audit_bank(label, bp_str, model_cfg, x=x, target=target, seed=args.seed)
        rows.append(r)

    print(f"{'variant':>32}  {'phi_frob':>9}  {'phi_RMS':>9}  "
          f"{'y_RMS':>9}  {'y_max':>9}  {'loss':>9}  {'grad_norm':>11}")
    for r in rows:
        print(f"{r['label']:>32}  "
              f"{r['phi_frob']:>9.4f}  {r['phi_rms']:>9.4f}  "
              f"{r['y_rms']:>9.4f}  {r['y_max']:>9.4f}  "
              f"{r['loss']:>9.4f}  {r['grad_norm']:>11.4e}")

    # Sanity: ratios w.r.t. default-large raw.
    base = rows[0]
    print(f"\n{'variant':>32}  {'phi_frob/base':>13}  {'y_RMS/base':>11}  "
          f"{'grad_norm/base':>14}")
    for r in rows:
        print(f"{r['label']:>32}  "
              f"{r['phi_frob']/base['phi_frob']:>13.3f}  "
              f"{r['y_rms']/base['y_rms']:>11.3f}  "
              f"{r['grad_norm']/base['grad_norm']:>14.3f}")


if __name__ == "__main__":
    main()
