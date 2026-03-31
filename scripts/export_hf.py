from __future__ import annotations

import argparse

from stj.config import TrainConfig
from stj.train import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a JAX spectral transformer bundle for HF/PyTorch use.")
    parser.add_argument("config", type=str, help="Path to the training config.")
    parser.add_argument("output_dir", type=str, help="Where to write the export bundle.")
    parser.add_argument("--resume-from", type=str, default=None, help="Checkpoint directory to load.")
    args, overrides = parser.parse_known_args()
    cfg = TrainConfig.load(args.config, overrides=overrides)
    if args.resume_from:
        cfg.checkpoint.resume_from = args.resume_from
    trainer = Trainer(cfg)
    trainer.export(args.output_dir)


if __name__ == "__main__":
    main()

