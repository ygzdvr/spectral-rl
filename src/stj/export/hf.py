from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from flax import nnx


def _flatten_dict(tree: Any, prefix: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    if isinstance(tree, dict):
        out: dict[str, np.ndarray] = {}
        for key, value in tree.items():
            out.update(_flatten_dict(value, prefix + (str(key),)))
        return out
    name = ".".join(prefix)
    array = np.asarray(tree)
    if prefix and prefix[-1] == "kernel" and array.ndim == 2:
        array = array.T
    return {name: array}


def export_hf_bundle(model, output_dir: str | Path, config_dict: dict[str, Any]) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    flattened = _flatten_dict(params)
    np.savez(output_dir / "model_weights.npz", **flattened)
    (output_dir / "config.json").write_text(json.dumps(config_dict, indent=2))
    manifest = {
        "format": "jax-hf-export-bundle",
        "weight_file": "model_weights.npz",
        "transposed_2d_kernels": True,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    try:
        from safetensors.numpy import save_file

        save_file(flattened, str(output_dir / "model.safetensors"))
    except Exception:
        pass
    return output_dir

