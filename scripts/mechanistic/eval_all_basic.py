#!/usr/bin/env python3
"""Run eval_accuracy on all completed mechanistic checkpoints and save results to CSV."""
from __future__ import annotations

import csv
import subprocess
import re
import sys
from pathlib import Path

REPO = Path("/home/tt6444/spectral-transformer-jax")
CONFIG_DIR = REPO / "configs" / "mechanistic"
CKPT_DIR = Path("/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100/checkpoints")
OUT_CSV = Path("/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100/results/mechanistic_accuracy.csv")

ALL_TASKS = [
    "copy", "induction", "selective_copy", "associative", "needle",
    "counting", "parity", "state_tracking",
    "copy_count", "state_retrieve", "selective_parity",
]
MIXERS = [
    "attn", "stu", "mamba",
    "attn_stu", "attn_mamba", "stu_mamba", "attn_stu_mamba",
    "stu_sandwich", "alt_attn_stu", "alt_attn_mamba", "alt_stu_mamba",
    "alt_attn_stu_mamba", "alt_attn_stu_sandwich",
]

EVAL_SCRIPT = str(REPO / "scripts" / "mechanistic" / "eval_accuracy.py")


def run_eval(config_path: str, task: str) -> dict | None:
    """Run eval_accuracy.py and parse output."""
    cmd = [
        sys.executable, EVAL_SCRIPT,
        "--config", config_path,
        "--task", task,
        "--num-batches", "20",
        "--batch-size", "64",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        output = result.stdout + result.stderr
    except Exception as e:
        print(f"  ERROR: {e}")
        return None

    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode})")
        # Print last few lines for debugging
        for line in output.strip().split("\n")[-5:]:
            print(f"    {line}")
        return None

    # Parse key=value lines from the ===...=== block
    metrics = {}
    for line in output.split("\n"):
        line = line.strip()
        m = re.match(r"(\w+):\s+([\d.]+)", line)
        if m:
            metrics[m.group(1)] = float(m.group(2))
        # Also capture region
        if line.startswith("Region:"):
            metrics["region"] = line.split(":", 1)[1].strip()

    return metrics if metrics else None


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for task in ALL_TASKS:
        for mixer in MIXERS:
            config = CONFIG_DIR / f"{task}-{mixer}.yaml"
            ckpt = CKPT_DIR / f"mech-{task}-{mixer}"
            if not config.exists():
                continue
            if not ckpt.exists():
                print(f"SKIP {task}/{mixer} — no checkpoint")
                continue

            print(f"EVAL {task}/{mixer} ...", flush=True)
            metrics = run_eval(str(config), task)
            if metrics is None:
                print(f"  SKIP (no metrics)")
                continue

            row = {"task": task, "mixer": mixer}
            row.update(metrics)
            all_rows.append(row)
            print(f"  => token_accuracy={metrics.get('token_accuracy', '?')}")

    all_keys = set()
    for row in all_rows:
        all_keys.update(row.keys())
    cols = ["task", "mixer", "region", "token_accuracy", "seq_accuracy"]
    for k in sorted(all_keys):
        if k not in cols:
            cols.append(k)

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    print(f"\nSaved {len(all_rows)} results to {OUT_CSV}")


if __name__ == "__main__":
    main()
