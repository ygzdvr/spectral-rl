#!/usr/bin/env python3
"""Video encoder training entry point.

Usage:
    uv run python scripts/video/train.py configs/video-ablations/k400-s-12a.yaml [overrides...]
"""
from __future__ import annotations

import argparse

from stj.config import VideoTrainConfig
from stj.train.video_trainer import VideoTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a video encoder")
    parser.add_argument("config", type=str, help="Path to YAML config file")
    args, overrides = parser.parse_known_args()

    cfg = VideoTrainConfig.load(args.config, overrides=overrides)
    trainer = VideoTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
