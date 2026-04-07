"""Count model parameters for mechanistic configs and write a CSV manifest."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import jax
from flax import nnx

from stj.config import TrainConfig
from stj.models import OLMoJax


def count_params(config_path: Path) -> dict[str, object]:
    cfg = TrainConfig.load(config_path)
    model = OLMoJax(cfg.model, rngs=nnx.Rngs(cfg.seed))
    n_params = sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    return {
        "config_path": str(config_path),
        "task": config_path.stem.split("-")[0],
        "mixer": config_path.stem[len(config_path.stem.split("-")[0]) + 1 :],
        "block_type": str(cfg.model.block_type),
        "d_model": cfg.model.d_model,
        "n_layers": cfg.model.n_layers,
        "n_heads": cfg.model.n_heads,
        "n_params": n_params,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    config_dir = Path(args.config_dir)
    rows = [count_params(path) for path in sorted(config_dir.glob("*.yaml"))]
    if not rows:
        raise SystemExit(f"No configs found in {config_dir}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["config_path", "task", "mixer", "block_type", "d_model", "n_layers", "n_heads", "n_params"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(output)
    for row in rows:
        print(
            f"{row['task']:16s} {row['mixer']:16s} "
            f"d={row['d_model']:>3} L={row['n_layers']:>2} H={row['n_heads']:>2} params={row['n_params']:,}"
        )


if __name__ == "__main__":
    main()
