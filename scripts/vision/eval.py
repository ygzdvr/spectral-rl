#!/usr/bin/env python3
"""Vision encoder evaluation entry point.

Usage:
    uv run python scripts/vision/eval.py configs/vision-ablations/vit-s-12a.yaml --resume-from <checkpoint>
"""
from __future__ import annotations

import argparse

from stj.config import VisionTrainConfig
from stj.train.vision_trainer import VisionTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a vision encoder")
    parser.add_argument("config", type=str, help="Path to YAML config file")
    parser.add_argument("--resume-from", type=str, required=True, help="Checkpoint path")
    args, overrides = parser.parse_known_args()

    overrides.append(f"checkpoint.resume_from={args.resume_from}")
    cfg = VisionTrainConfig.load(args.config, overrides=overrides)
    trainer = VisionTrainer(cfg)
    metrics = trainer.evaluate()
    print(f"Top-1: {metrics['top1_acc']:.4f}  Top-5: {metrics['top5_acc']:.4f}  Loss: {metrics['loss']:.4f}")


if __name__ == "__main__":
    main()
