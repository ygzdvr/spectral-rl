"""Evaluate a single parameterized task. Standalone script for SSH execution."""
from __future__ import annotations
import argparse
import sys
import os
import numpy as np

# Fix imports
sys.path.insert(0, os.path.dirname(__file__))

from eval_accuracy import load_model, predict_tokens, PAD, SEP, QUERY, CONTENT_LO
from eval_parameterized import PARAMETERIZED_ACCURACY_FNS

from stj.config import TrainConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.task not in PARAMETERIZED_ACCURACY_FNS:
        print(f"Unknown task: {args.task}")
        sys.exit(1)

    cfg = TrainConfig.load(args.config)

    # Find latest checkpoint
    from stj.checkpoint import OrbaxManager
    manager = OrbaxManager(cfg.checkpoint.save_dir, keep_last=1)
    ckpt_path = manager.latest_checkpoint()
    if ckpt_path is None:
        print(f"No checkpoint found in {cfg.checkpoint.save_dir}")
        sys.exit(1)

    model = load_model(cfg, ckpt_path)

    eval_path = cfg.data.eval_paths[0]
    record_length = cfg.model.max_sequence_length + 1
    mm = np.memmap(eval_path, dtype=np.uint16, mode="r").reshape(-1, record_length)

    acc_fn = PARAMETERIZED_ACCURACY_FNS[args.task]
    all_results = []
    for batch_idx in range(args.num_batches):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, mm.shape[0])
        if start >= mm.shape[0]:
            break
        records = np.array(mm[start:end])
        input_ids = records[:, :-1].astype(np.int32)
        preds = predict_tokens(model, input_ids)
        result = acc_fn(records, preds, cfg.model.max_sequence_length)
        all_results.append(result)

    agg = {}
    for key in all_results[0]:
        if key == "region":
            agg["region"] = all_results[0]["region"]
        else:
            agg[key] = np.mean([r[key] for r in all_results])

    for key, val in agg.items():
        if key != "region":
            print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
