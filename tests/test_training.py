from pathlib import Path
import sys
import types

import jax
import numpy as np
import pytest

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


def test_training_wandb_offline_smoke(tmp_path: Path):
    logged: list[tuple[dict[str, float], int | None]] = []
    init_kwargs: dict[str, object] = {}

    class DummyRun:
        def log(self, metrics, step=None):
            logged.append((dict(metrics), step))

        def finish(self):
            logged.append(({"finished": 1.0}, None))

    wandb_stub = types.SimpleNamespace(
        init=lambda **kwargs: init_kwargs.update(kwargs) or DummyRun(),
    )
    original_wandb = sys.modules.get("wandb")
    sys.modules["wandb"] = wandb_stub

    try:
        cfg = TrainConfig.new(
            run_name="wandb-offline",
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
                "save_dir": str(tmp_path / "run-wandb"),
                "save_every": 10,
                "keep_last": 2,
            },
            eval={
                "eval_every": 10,
                "max_batches": 1,
            },
            wandb={
                "enabled": True,
                "mode": "offline",
                "project": "test-project",
                "dir": str(tmp_path / "wandb"),
                "tags": ["smoke"],
            },
        )
        trainer = Trainer(cfg)
        trainer.train(max_steps=2)
    finally:
        if original_wandb is None:
            sys.modules.pop("wandb", None)
        else:
            sys.modules["wandb"] = original_wandb

    assert init_kwargs["mode"] == "offline"
    assert init_kwargs["project"] == "test-project"
    assert init_kwargs["name"] == "wandb-offline"
    assert any("train/loss" in metrics for metrics, _ in logged)
    assert logged[-1][0] == {"finished": 1.0}


def test_sum_across_processes_aggregates_all_hosts(monkeypatch):
    trainer = Trainer.__new__(Trainer)
    trainer.process_count = 2

    def fake_process_allgather(metrics):
        assert metrics == {"tokens": np.asarray(5.0), "loss": np.asarray(12.5)}
        return {
            "tokens": np.asarray([5.0, 7.0]),
            "loss": np.asarray([12.5, 20.5]),
        }

    monkeypatch.setattr("stj.train.trainer.multihost_utils.process_allgather", fake_process_allgather)

    reduced = trainer._sum_across_processes({"tokens": 5.0, "loss": 12.5})

    assert reduced == {"tokens": 12.0, "loss": 33.0}


@pytest.mark.parametrize(
    ("name", "layer_block_types"),
    [
        ("attn-mamba", ["attn", "mamba", "attn", "mamba"]),
        ("attn-stu", ["attn", "stu", "attn", "stu"]),
        ("mamba-stu", ["mamba", "stu", "mamba", "stu"]),
    ],
)
def test_alternating_layer_types_train_eval_resume(tmp_path: Path, name: str, layer_block_types: list[str]):
    run_dir = tmp_path / name
    cfg = TrainConfig.new(
        run_name=name,
        max_steps=1,
        log_every=1,
        model={
            "vocab_size": 64,
            "d_model": 32,
            "n_layers": len(layer_block_types),
            "n_heads": 4,
            "max_sequence_length": 8,
            "block_type": layer_block_types[0],
            "layer_block_types": layer_block_types,
            "stu_num_eigh": 4,
            "mamba_expand": 2,
        },
        data={
            "global_batch_size": 4,
            "microbatch_size": 2,
        },
        checkpoint={
            "save_dir": str(run_dir),
            "save_every": 1,
            "keep_last": 2,
        },
        eval={
            "eval_every": 10,
            "max_batches": 1,
        },
    )

    trainer = Trainer(cfg)
    trainer.train(max_steps=1)
    latest = trainer.checkpoints.latest_checkpoint()
    assert latest is not None

    metrics = trainer.evaluate()
    assert metrics["tokens"] > 0
    assert np.isfinite(metrics["loss"])
    assert np.isfinite(metrics["perplexity"])

    resumed_cfg = TrainConfig.load(run_dir / "config.yaml")
    resumed_cfg.checkpoint.resume_from = str(latest)
    resumed = Trainer(resumed_cfg)
    resumed_metrics = resumed.evaluate()

    assert int(jax.device_get(resumed.loop_state.step)) == 1
    assert resumed_metrics["tokens"] > 0
    assert np.isfinite(resumed_metrics["loss"])
