from pathlib import Path

from stj.config import TrainConfig
from stj.train import Trainer


def test_training_smoke(tmp_path: Path):
    cfg = TrainConfig.new(
        run_name="smoke",
        max_steps=2,
        log_every=1,
        model={
            "vocab_size": 64,
            "d_model": 32,
            "n_layers": 2,
            "n_heads": 4,
            "max_sequence_length": 8,
            "block_type": "attn_stu_mamba",
            "stu_num_eigh": 4,
            "mamba_expand": 2,
        },
        data={
            "global_batch_size": 4,
            "microbatch_size": 2,
        },
        checkpoint={
            "save_dir": str(tmp_path / "run"),
            "save_every": 1,
            "keep_last": 2,
        },
        eval={
            "eval_every": 10,
            "max_batches": 1,
        },
    )
    trainer = Trainer(cfg)
    trainer.train(max_steps=2)
    latest = trainer.checkpoints.latest_checkpoint()
    assert latest is not None
    assert latest.exists()

