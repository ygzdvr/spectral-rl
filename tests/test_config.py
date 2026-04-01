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
    assert restored.model.layer_block_types == cfg.model.layer_block_types
    assert restored.wandb.enabled is True
    assert restored.wandb.mode == "offline"


def test_config_roundtrip_with_layer_block_types(tmp_path: Path):
    cfg = TrainConfig.new(
        run_name="layer-schedule",
        model={
            "n_layers": 4,
            "block_type": "attn",
            "layer_block_types": ["attn", "mamba", "attn", "mamba"],
        },
    )

    path = tmp_path / "layer-config.yaml"
    cfg.save(path)
    restored = TrainConfig.load(path)

    assert restored.model.resolved_block_types() == cfg.model.resolved_block_types()


def test_alternating_configs_load():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    config_names = [
        "150m-alternating-attn-mamba.yaml",
        "150m-alternating-attn-stu.yaml",
        "150m-alternating-mamba-stu.yaml",
    ]

    for name in config_names:
        cfg = TrainConfig.load(config_dir / name)
        assert len(cfg.model.layer_block_types) == cfg.model.n_layers


def test_layer_ablation_configs_load():
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "layer-ablations"
    config_names = [
        "150m-layer-ablation-attn-stu.yaml",
        "150m-layer-ablation-attn-mamba.yaml",
        "150m-layer-ablation-stu-mamba.yaml",
    ]

    for name in config_names:
        cfg = TrainConfig.load(config_dir / name)
        assert len(cfg.model.layer_block_types) == cfg.model.n_layers
