from pathlib import Path

from stj.config import TrainConfig


def test_config_roundtrip(tmp_path: Path):
    cfg = TrainConfig.new(
        run_name="roundtrip",
        max_steps=3,
        wandb={"enabled": True, "mode": "offline", "project": "roundtrip-project"},
    )
    path = tmp_path / "config.yaml"
    cfg.save(path)
    restored = TrainConfig.load(path)
    assert restored.run_name == "roundtrip"
    assert restored.max_steps == 3
    assert restored.model.block_type == cfg.model.block_type
    assert restored.wandb.enabled is True
    assert restored.wandb.mode == "offline"
