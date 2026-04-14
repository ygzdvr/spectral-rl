"""Launch the full mechanistic suite and save graphable outputs."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path


TASKS = [
    "copy", "induction", "associative", "selective_copy", "needle",
    "counting", "parity", "state_tracking",
    "copy_count", "state_retrieve", "selective_parity",
]
MIXERS = [
    "attn", "stu", "mamba", "attn_stu", "attn_mamba", "stu_mamba", "attn_stu_mamba",
    "stu_sandwich", "alt_attn_stu", "alt_attn_mamba", "alt_stu_mamba", "alt_attn_stu_mamba",
    "alt_attn_stu_sandwich",
]


def run_and_log(cmd: list[str], log_path: Path, *, env: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        log_file.write(f"$ {' '.join(cmd)}\n\n")
        log_file.flush()
        subprocess.run(cmd, check=True, stdout=log_file, stderr=subprocess.STDOUT, env=env)


def extract_metric(log_path: Path, key: str) -> str:
    prefix = f"{key}:"
    for line in reversed(log_path.read_text().splitlines()):
        stripped = line.strip()
        if stripped.startswith(prefix):
            return stripped.split(":", 1)[1].strip()
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=str, default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--data-dir", type=str, default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-probes")
    parser.add_argument("--run-dir", type=str, default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs")
    parser.add_argument("--config-dir", type=str, default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--scale", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--train-samples", type=int, default=100_000)
    parser.add_argument("--eval-samples", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--global-batch-size", type=int, default=128)
    parser.add_argument("--microbatch-size", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=20)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    config_dir = Path(args.config_dir) if args.config_dir else repo_root / "configs" / "mechanistic"
    run_dir = Path(args.run_dir)
    logs_dir = run_dir / "logs"
    results_dir = run_dir / "results"
    manifests_dir = run_dir / "manifests"
    for path in [Path(args.data_dir), config_dir, logs_dir, results_dir, manifests_dir, run_dir / "checkpoints"]:
        path.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("JAX_TRACEBACK_FILTERING", "off")

    base_cmd = [sys.executable]

    print("Generating synthetic datasets...", flush=True)

    run_and_log(
        base_cmd
        + [
            str(repo_root / "scripts" / "mechanistic" / "generate_tasks.py"),
            "--output-dir",
            args.data_dir,
            "--seq-len",
            str(args.seq_len),
            "--train-samples",
            str(args.train_samples),
            "--eval-samples",
            str(args.eval_samples),
        ],
        logs_dir / "generate_tasks.log",
        env=env,
    )

    print("Generating parameter-matched configs...", flush=True)
    run_and_log(
        base_cmd
        + [
            str(repo_root / "scripts" / "mechanistic" / "make_configs.py"),
            "--data-dir",
            args.data_dir,
            "--run-dir",
            args.run_dir,
            "--config-dir",
            str(config_dir),
            "--seq-len",
            str(args.seq_len),
            "--max-steps",
            str(args.max_steps),
            "--scale",
            args.scale,
            "--learning-rate",
            str(args.learning_rate),
            "--global-batch-size",
            str(args.global_batch_size),
            "--microbatch-size",
            str(args.microbatch_size),
            "--eval-batches",
            str(args.eval_batches),
        ],
        logs_dir / "make_configs.log",
        env=env,
    )

    param_manifest = manifests_dir / f"param_counts_{args.scale}.csv"
    print(f"Counting parameters into {param_manifest}...", flush=True)
    cpu_env = dict(env)
    cpu_env["JAX_PLATFORMS"] = "cpu"

    run_and_log(
        base_cmd
        + [
            str(repo_root / "scripts" / "mechanistic" / "count_params.py"),
            "--config-dir",
            str(config_dir),
            "--output",
            str(param_manifest),
        ],
        logs_dir / "count_params.log",
        env=cpu_env,
    )

    results_path = results_dir / f"mechanistic_results_{args.scale}.csv"
    with results_path.open("w", newline="", buffering=1) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "mixer",
                "status",
                "train_seconds",
                "token_accuracy",
                "seq_accuracy",
                "region",
                "config_path",
                "train_log",
                "eval_log",
                "checkpoint_dir",
            ],
        )
        writer.writeheader()
        f.flush()

        for task in TASKS:
            for mixer in MIXERS:
                config_path = config_dir / f"{task}-{mixer}.yaml"
                checkpoint_dir = run_dir / "checkpoints" / f"mech-{task}-{mixer}"
                train_log = logs_dir / f"train_{task}_{mixer}.log"
                eval_log = logs_dir / f"eval_{task}_{mixer}.log"
                started = time.time()
                status = "ok"
                token_accuracy = ""
                seq_accuracy = ""
                region = ""

                try:
                    print(f"Training {task} / {mixer}...", flush=True)
                    run_and_log(
                        base_cmd + [str(repo_root / "scripts" / "train.py"), str(config_path)],
                        train_log,
                        env=env,
                    )
                    print(f"Evaluating {task} / {mixer}...", flush=True)
                    run_and_log(
                        base_cmd
                        + [
                            str(repo_root / "scripts" / "mechanistic" / "eval_accuracy.py"),
                            "--config",
                            str(config_path),
                            "--task",
                            task,
                            "--num-batches",
                            str(args.eval_batches),
                        ],
                        eval_log,
                        env=env,
                    )
                    token_accuracy = extract_metric(eval_log, "token_accuracy")
                    seq_accuracy = extract_metric(eval_log, "seq_accuracy")
                    region = extract_metric(eval_log, "Region")
                except subprocess.CalledProcessError:
                    status = "failed"
                    print(f"FAILED {task} / {mixer}", flush=True)

                writer.writerow(
                    {
                        "task": task,
                        "mixer": mixer,
                        "status": status,
                        "train_seconds": f"{time.time() - started:.2f}",
                        "token_accuracy": token_accuracy,
                        "seq_accuracy": seq_accuracy,
                        "region": region,
                        "config_path": str(config_path),
                        "train_log": str(train_log),
                        "eval_log": str(eval_log),
                        "checkpoint_dir": str(checkpoint_dir),
                    }
                )
                f.flush()
                print(
                    f"Finished {task} / {mixer} status={status} token_accuracy={token_accuracy or 'NA'} "
                    f"seq_accuracy={seq_accuracy or 'NA'}",
                    flush=True,
                )

    print(f"Results CSV: {results_path}", flush=True)


if __name__ == "__main__":
    main()
