"""Pilot-test parameterized tasks on 3 key architectures to find differentiating ones.

Generates configs on the fly, trains, evaluates, and reports which tasks
show >15% spread between attn and stu (i.e., are differentiating).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
os.environ.setdefault("PYTHONUNBUFFERED", "1")
import sys
from pathlib import Path

# Use the same template as make_configs.py
CONFIG_TEMPLATE = """\
run_name: mech-{task}-{mixer}
seed: 42
compute_dtype: bf16
param_dtype: fp32
optimizer_dtype: fp32
remat: none
max_steps: {max_steps}
log_every: 50

model:
  vocab_size: 64
  d_model: {d_model}
  n_layers: 6
  n_heads: 4
  max_sequence_length: 256
  mlp_ratio: 2.0
  block_type: {block_type}{layer_block_types}
  attn_ratio: 1.0
  stu_ratio: 1.0
  mamba_ratio: 1.0
  rope: {rope}
  alibi: false
  sliding_window: null
  attention_dropout: 0.0
  residual_dropout: 0.0
  embedding_dropout: 0.0
  tie_embeddings: true
  stu_num_eigh: 16
  stu_use_hankel_L: false
  stu_use_approx: true
  mamba_d_state: 64
  mamba_expand: 2
  mamba_d_conv: 4
  mamba_version: 1
  compute_dtype: bf16

optimizer:
  optimizer_type: adamw
  learning_rate: 0.0003
  weight_decay: 0.0
  max_grad_norm: 1.0

scheduler:
  scheduler_type: cosine
  warmup_steps: 200
  min_lr_ratio: 0.01

data:
  train_paths:
    - {data_dir}/{task}/train_raw.npy
  eval_paths:
    - {data_dir}/{task}/eval_raw.npy
  train_loss_mask_paths:
    - {data_dir}/{task}/train_loss_mask.npy
  eval_loss_mask_paths:
    - {data_dir}/{task}/eval_loss_mask.npy
  global_batch_size: 128
  microbatch_size: 128
  shuffle: true
  seed: 42
  memmap_dtype: uint16
  save_data_indices: false
  ignore_index: 0

checkpoint:
  save_dir: {run_dir}/checkpoints/mech-{task}-{mixer}
  save_every: 500
  keep_last: 2

partition:
  mesh_shape: [1, 1]
  axis_names: [data, model]

eval:
  eval_every: 500
  max_batches: 20

wandb:
  enabled: false
  mode: offline
  dir: {run_dir}/wandb
  project: spectral-transformer-jax
  tags: [{task}, {mixer}, mechanistic, parameterized]
"""

PILOT_MIXERS = {
    "attn": {"block_type": "attn", "d_model": 128, "rope": "true", "layer_block_types": ""},
    "stu": {"block_type": "stu", "d_model": 140, "rope": "false", "layer_block_types": ""},
    "alt_attn_stu": {
        "block_type": "attn", "d_model": 128, "rope": "true",
        "layer_block_types": "\n  layer_block_types: [attn, stu, attn, stu, attn, stu]",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-probes-h100")
    parser.add_argument("--run-dir", default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100")
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--results-csv", default=None)
    parser.add_argument("--tasks", nargs="*", default=None, help="Subset of tasks to run")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    config_dir = Path(args.config_dir) if args.config_dir else repo_root / "configs" / "mechanistic"
    config_dir.mkdir(parents=True, exist_ok=True)
    results_csv = Path(args.results_csv) if args.results_csv else Path(args.run_dir) / "results" / "parameterized_pilot.csv"
    results_csv.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repo_root / "scripts" / "mechanistic"))
    from generate_parameterized_tasks import PARAMETERIZED_TASKS
    from eval_parameterized import PARAMETERIZED_ACCURACY_FNS

    task_names = args.tasks if args.tasks else sorted(PARAMETERIZED_TASKS.keys())
    train_script = str(repo_root / "scripts" / "train.py")
    eval_script = str(repo_root / "scripts" / "mechanistic" / "eval_accuracy.py")
    # Use the venv python directly instead of sys.executable
    venv_python = str(repo_root / ".venv" / "bin" / "python")

    results = []

    for task in task_names:
        if task not in PARAMETERIZED_TASKS:
            print(f"SKIP unknown task: {task}")
            continue

        task_results = {}
        for mixer_name, mixer_cfg in PILOT_MIXERS.items():
            config_path = config_dir / f"{task}-{mixer_name}.yaml"
            ckpt_dir = Path(args.run_dir) / "checkpoints" / f"mech-{task}-{mixer_name}"

            # Generate config
            content = CONFIG_TEMPLATE.format(
                task=task, mixer=mixer_name,
                block_type=mixer_cfg["block_type"],
                d_model=mixer_cfg["d_model"],
                rope=mixer_cfg["rope"],
                layer_block_types=mixer_cfg["layer_block_types"],
                max_steps=args.max_steps,
                data_dir=args.data_dir,
                run_dir=args.run_dir,
            )
            config_path.write_text(content)

            # Skip if already trained
            if ckpt_dir.exists() and any(ckpt_dir.glob("step_*")):
                print(f"SKIP {task}/{mixer_name} (checkpoint exists)")
            else:
                print(f"Training {task}/{mixer_name}...", flush=True)
                result = subprocess.run(
                    [venv_python, train_script, str(config_path)],
                    capture_output=True, text=True,
                )
                if result.returncode != 0:
                    print(f"FAILED training {task}/{mixer_name}")
                    task_results[mixer_name] = None
                    continue

            # Evaluate — use standalone eval script
            print(f"Evaluating {task}/{mixer_name}...", flush=True)
            eval_param_script = str(repo_root / "scripts" / "mechanistic" / "eval_parameterized_task.py")
            eval_env = os.environ.copy()
            eval_result = subprocess.run(
                [venv_python, eval_param_script,
                 "--config", str(config_path),
                 "--task", task,
                 "--num-batches", "20",
                 "--batch-size", "64"],
                capture_output=True, text=True,
                cwd=str(repo_root),
                env=eval_env,
            )

            if eval_result.returncode != 0:
                print(f"FAILED eval {task}/{mixer_name}: {eval_result.stderr[-200:]}")
                task_results[mixer_name] = None
                continue

            # Parse token_accuracy
            for line in eval_result.stdout.split("\n"):
                if "token_accuracy:" in line:
                    acc = float(line.split(":")[1].strip())
                    task_results[mixer_name] = acc
                    print(f"  {mixer_name}: {acc:.4f}")

        # Check if differentiating
        accs = [v for v in task_results.values() if v is not None]
        if len(accs) >= 2:
            spread = max(accs) - min(accs)
            is_diff = spread > 0.15 and min(accs) < 0.95
            status = "DIFF" if is_diff else "easy" if min(accs) > 0.95 else "hard" if max(accs) < 0.10 else "weak"
        else:
            spread = 0
            status = "incomplete"

        row = {"task": task, "status": status, "spread": f"{spread:.3f}"}
        row.update({f"acc_{k}": f"{v:.4f}" if v is not None else "" for k, v in task_results.items()})
        results.append(row)
        print(f"  => {task}: {status} (spread={spread:.3f})")

    # Write results
    if results:
        cols = ["task", "status", "spread"] + [f"acc_{m}" for m in PILOT_MIXERS]
        with open(results_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults: {results_csv}")
        diff_count = sum(1 for r in results if r["status"] == "DIFF")
        print(f"Differentiating: {diff_count}/{len(results)}")


if __name__ == "__main__":
    main()
