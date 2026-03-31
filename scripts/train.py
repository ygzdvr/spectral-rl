from __future__ import annotations

import argparse

from stj.config import TrainConfig
from stj.train import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the JAX spectral transformer.")
    parser.add_argument("config", type=str, help="Path to a YAML config file.")
    args, overrides = parser.parse_known_args()
    cfg = TrainConfig.load(args.config, overrides=overrides)
    trainer = Trainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()

