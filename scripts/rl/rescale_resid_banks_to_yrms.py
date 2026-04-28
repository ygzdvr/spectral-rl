#!/usr/bin/env python3
"""Rescale each residualized bank by a single global scalar so its
STUMixer output y_RMS matches default-large's, on a fixed-input audit.

This is Path B from the advisor: "If two banks produce ~equal activation
RMS, optimization should be apples-to-apples. If they don't, ... add a
y_RMS-matched control variant." We're rescaling so the residualization
canary is y_RMS-fair, not Frob-fair.

Output: ``<bank-dir-out>/<name>_yrms.npz`` for each input bank, plus a
post-rescale audit table (Frob, y_RMS/default, grad_norm/default,
gram_eff_rank, max_coh, min/max column L2, near-zero column count).
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from flax import nnx  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from stj.config import ModelConfig  # noqa: E402
from stj.models.stu import STUMixer  # noqa: E402


def _make_mix(model_cfg: dict, *, bank_path: str | None, seed: int = 0) -> STUMixer:
    valid = {f.name for f in dataclasses.fields(ModelConfig)}
    cfg = ModelConfig(**{
        **{k: v for k, v in model_cfg.items() if k in valid},
        "stu_filter_bank_path": bank_path,
    })
    return STUMixer(cfg, rngs=nnx.Rngs(seed))


def _audit_one(label: str, bank_path: str | None, model_cfg: dict, *,
               x: jax.Array, target: jax.Array, seed: int = 0) -> dict:
    mix = _make_mix(model_cfg, bank_path=bank_path, seed=seed)
    phi = np.asarray(mix.phi)
    L, F = phi.shape
    l2 = np.linalg.norm(phi, axis=0)
    frob = float(np.linalg.norm(phi))
    bn = phi / (l2[None, :] + 1e-12)
    G = bn.T @ bn
    np.fill_diagonal(G, 0.0)
    max_coh = float(np.abs(G).max())
    s = np.linalg.svd(phi, compute_uv=False)
    p = s / (s.sum() + 1e-12)
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    near_zero = int((l2 < 1e-6).sum())

    y = mix(x)
    y_rms = float(jnp.sqrt(jnp.mean(y ** 2)))

    def loss_fn(model, x_, t_):
        return 0.5 * jnp.mean((model(x_) - t_) ** 2)
    grad_fn = nnx.value_and_grad(loss_fn, argnums=0)
    _, grads = grad_fn(mix, x, target)
    gn_sq = 0.0
    for path, g in nnx.to_flat_state(grads):
        arr = g.value if hasattr(g, "value") else g
        if arr is not None and hasattr(arr, "shape"):
            gn_sq += float(jnp.sum(arr ** 2))
    return {
        "label": label, "bank_path": bank_path,
        "phi_shape": (L, F), "frob": frob,
        "min_l2": float(l2.min()), "max_l2": float(l2.max()),
        "near_zero_cols": near_zero,
        "max_coh": max_coh, "eff_rank": eff_rank,
        "y_rms": y_rms,
        "grad_norm": float(np.sqrt(gn_sq)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-config", type=Path,
                   default=Path("configs/rl-ablations-dmdphase-norm/humanoid-stu-default-large.yaml"))
    p.add_argument("--bank-dir-in", type=Path, required=True,
                   help="Source dir of residualized banks (frob-matched).")
    p.add_argument("--bank-dir-out", type=Path, required=True,
                   help="Where to save y_RMS-rescaled copies.")
    p.add_argument("--banks", nargs="+", required=True,
                   help="Bank filenames (within bank-dir-in) to rescale.")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg_dict = OmegaConf.to_container(OmegaConf.load(args.base_config), resolve=True)
    model_cfg = cfg_dict["model"]
    d_model = int(model_cfg["d_model"])
    rng = np.random.default_rng(args.seed)
    x = jnp.asarray(rng.standard_normal((args.batch, args.seq_len, d_model)).astype(np.float32))
    target = jnp.zeros_like(x)

    # 1) Establish default-large reference y_RMS.
    base = _audit_one("default-large (raw)", None, model_cfg,
                       x=x, target=target, seed=args.seed)
    target_y_rms = base["y_rms"]
    print(f"\nReference: default-large (raw)  y_RMS = {target_y_rms:.6f}, "
          f"Frob = {base['frob']:.4f}, grad_norm = {base['grad_norm']:.4e}\n")

    # 2) For each residualized bank, measure y_RMS at frob-matched scale,
    #    then rescale by k = target_y_rms / measured_y_rms.
    args.bank_dir_out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = [base]
    for fname in args.banks:
        in_path = args.bank_dir_in / fname
        if not in_path.exists():
            print(f"  [skip] {in_path} not found")
            continue

        # Audit pre-rescale.
        pre = _audit_one(f"{fname} (pre)", str(in_path), model_cfg,
                          x=x, target=target, seed=args.seed)
        k = target_y_rms / max(pre["y_rms"], 1e-12)

        # Apply scalar rescale, save.
        d = np.load(in_path, allow_pickle=True)
        bank_in = np.asarray(d["bank"]).astype(np.float64)
        bank_out = (bank_in * k).astype(np.float32)
        out_path = args.bank_dir_out / fname.replace(".npz", "_yrms.npz")
        save_kwargs = dict(d)  # carry over all metadata fields.
        save_kwargs["bank"] = bank_out
        save_kwargs["yrms_rescale_factor"] = np.float64(k)
        save_kwargs["yrms_target"] = np.float64(target_y_rms)
        # Re-derive Frob etc.
        save_kwargs["frob_norm"] = np.float64(np.linalg.norm(bank_out))
        np.savez(out_path, **save_kwargs)

        # Audit post-rescale (different bank file).
        post = _audit_one(f"{fname} (yrms)", str(out_path), model_cfg,
                           x=x, target=target, seed=args.seed)
        post["rescale"] = k
        rows.append(post)
        print(f"  {fname:>32}: pre y_RMS={pre['y_rms']:.4f} "
              f"→ k={k:.4f} → post y_RMS={post['y_rms']:.4f}, "
              f"saved {out_path.name}")

    # 3) Tabulate post-rescale audit.
    print(f"\n=== Post-rescale audit (input batch fixed, seed={args.seed}) ===")
    print(f"{'variant':>40}  "
          f"{'Frob':>8}  {'yRMS/def':>9}  {'gradN/def':>10}  "
          f"{'eff_rk':>7}  {'maxCoh':>7}  {'minL2':>8}  {'maxL2':>8}  "
          f"{'nzero':>5}")
    base_y = base["y_rms"]
    base_g = base["grad_norm"]
    for r in rows:
        print(f"{r['label']:>40}  "
              f"{r['frob']:>8.4f}  "
              f"{r['y_rms']/base_y:>9.3f}  "
              f"{r['grad_norm']/base_g:>10.3f}  "
              f"{r['eff_rank']:>7.2f}  "
              f"{r['max_coh']:>7.4f}  "
              f"{r['min_l2']:>8.4f}  "
              f"{r['max_l2']:>8.4f}  "
              f"{r['near_zero_cols']:>5d}")


if __name__ == "__main__":
    main()
