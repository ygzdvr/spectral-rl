#!/usr/bin/env python3
"""Vision encoder training entry point.

Usage:
    uv run python scripts/vision/train.py configs/vision-ablations/vit-s-12a.yaml [overrides...]
"""
from __future__ import annotations

import argparse
import sys

from stj.config import VisionTrainConfig
from stj.train.vision_trainer import VisionTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a vision encoder")
    parser.add_argument("config", type=str, help="Path to YAML config file")
    args, overrides = parser.parse_known_args()

    cfg = VisionTrainConfig.load(args.config, overrides=overrides)
    trainer = VisionTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
