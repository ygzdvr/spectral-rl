from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable, Optional

import jax.numpy as jnp
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException


def dtype_from_name(name: str):
    mapping = {
        "fp32": jnp.float32,
        "float32": jnp.float32,
        "bf16": jnp.bfloat16,
        "bfloat16": jnp.bfloat16,
        "fp16": jnp.float16,
        "float16": jnp.float16,
        "int32": jnp.int32,
        "int64": jnp.int64,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype {name!r}") from exc


def dtype_name(dtype: Any) -> str:
    mapping = {
        jnp.float32: "fp32",
        jnp.bfloat16: "bf16",
        jnp.float16: "fp16",
        jnp.int32: "int32",
        jnp.int64: "int64",
    }
    return mapping.get(dtype, str(dtype))


class BaseConfig:
    @classmethod
    def new(cls, **kwargs):
        schema = OmegaConf.structured(cls)
        conf = OmegaConf.merge(schema, kwargs)
        return OmegaConf.to_object(conf)

    @classmethod
    def load(cls, path: str | Path, overrides: Optional[list[str]] = None):
        schema = OmegaConf.structured(cls)
        try:
            conf = OmegaConf.merge(schema, OmegaConf.load(str(path)))
            if overrides:
                conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(overrides))
            return OmegaConf.to_object(conf)
        except OmegaConfBaseException as exc:
            raise ValueError(str(exc)) from exc

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config=self, f=str(path))

    def asdict(self, exclude: Optional[Iterable[str]] = None) -> dict[str, Any]:
        data = asdict(self)
        if exclude:
            for key in exclude:
                data.pop(key, None)
        return data


class BlockType(StrEnum):
    attn = "attn"
    stu = "stu"
    stu_sandwich = "stu_sandwich"
    mamba = "mamba"
    attn_stu = "attn_stu"
    attn_mamba = "attn_mamba"
    stu_mamba = "stu_mamba"
    attn_stu_mamba = "attn_stu_mamba"
    mlp_only = "mlp_only"
    rnn = "rnn"
    lstm = "lstm"


class OptimizerType(StrEnum):
    adamw = "adamw"
    lionw = "lionw"
    lamb = "lamb"


class SchedulerType(StrEnum):
    constant = "constant"
    cosine = "cosine"
    linear = "linear"
    inverse_sqrt = "inverse_sqrt"
    max = "max"
    cosine_linear_envelope = "cosine_linear_envelope"


@dataclass
class ModelConfig(BaseConfig):
    vocab_size: int = 50_304
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    max_sequence_length: int = 2048
    mlp_ratio: float = 4.0
    activation: str = "swiglu"
    block_type: BlockType = BlockType.attn
    layer_block_types: list[BlockType] = field(default_factory=list)
    attn_ratio: float = 1.0
    stu_ratio: float = 1.0
    mamba_ratio: float = 1.0
    attn_heads: int = 0
    stu_heads: int = 0
    mamba_heads: int = 0
    rope: bool = True
    alibi: bool = False
    sliding_window: Optional[int] = None
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    embedding_dropout: float = 0.0
    tie_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    use_bias: bool = False
    stu_num_eigh: int = 64
    stu_use_hankel_L: bool = False
    stu_use_approx: bool = True
    # Optional: load a pre-built phase-modulated filter bank instead of the
    # default Hankel-SVD bank. The .npz must contain key "bank" of shape
    # (max_sequence_length, F) where F == stu_num_eigh. Built by
    # analysis/dmd_stu_init.py with the desired score_mode/gamma/q.
    # When unset (default), STUMixer uses the standard Hankel filters.
    stu_filter_bank_path: str | None = None
    mamba_d_state: int = 128
    mamba_expand: int = 2
    mamba_d_conv: int = 4
    mamba_headdim: int = 64
    mamba_ngroups: int = 1
    mamba_chunk_size: int = 256
    mamba_version: int = 1
    moe_num_experts: int = 1
    moe_top_k: int = 2
    moe_aux_loss_coeff: float = 0.01
    compute_dtype: str = "bf16"
    qk_norm: bool = False
    layer_scale: bool = False
    layer_scale_init: float = 1e-4
    drop_path_rate: float = 0.0
    rope_2d: bool = False
    rope_theta: float = 10000.0
    num_register_tokens: int = 0
    register_rope_theta: float = 100.0
    head_dropout: float = 0.0
    head_gating: bool = False

    def resolved_block_types(self) -> list[BlockType]:
        if not self.layer_block_types:
            return [self.block_type] * self.n_layers
        if len(self.layer_block_types) != self.n_layers:
            raise ValueError(
                "layer_block_types must have exactly one entry per layer: "
                f"expected {self.n_layers}, got {len(self.layer_block_types)}"
            )
        return list(self.layer_block_types)


class PoolingType(StrEnum):
    cls = "cls"
    mean = "mean"


class LossType(StrEnum):
    ce = "ce"
    bce = "bce"


@dataclass
class OptimizerConfig(BaseConfig):
    optimizer_type: OptimizerType = OptimizerType.adamw
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    max_grad_norm: Optional[float] = 1.0
    max_grad_norm_ratio: Optional[float] = None
    grad_norm_ema_beta: float = 0.95
    decay_norm_and_bias: bool = False
    decay_embeddings: bool = False
    selective_updates: bool = False


@dataclass
class SchedulerConfig(BaseConfig):
    scheduler_type: SchedulerType = SchedulerType.cosine
    warmup_steps: int = 1
    min_lr_ratio: float = 0.1
    inverse_sqrt_timescale: int = 10_000


@dataclass
class DataConfig(BaseConfig):
    train_paths: list[str] = field(default_factory=list)
    eval_paths: list[str] = field(default_factory=list)
    train_loss_mask_paths: list[str] = field(default_factory=list)
    eval_loss_mask_paths: list[str] = field(default_factory=list)
    global_batch_size: int = 128
    microbatch_size: int = 32
    shuffle: bool = True
    seed: int = 0
    memmap_dtype: str = "uint16"
    ignore_index: int = -100
    save_data_indices: bool = True
    train_index_path: Optional[str] = None
    eval_index_path: Optional[str] = None


@dataclass
class CheckpointConfig(BaseConfig):
    save_dir: str = "./runs/default"
    save_every: int = 100
    keep_last: int = 2
    resume_from: Optional[str] = None
    keep_best: bool = False
    best_metric: str = "eval/return_iqm"


@dataclass
class PartitionConfig(BaseConfig):
    mesh_shape: list[int] = field(default_factory=lambda: [1, 1])
    axis_names: list[str] = field(default_factory=lambda: ["data", "model"])
    logical_axis_rules: list[list[str]] = field(
        default_factory=lambda: [
            ["batch", "data"],
            ["embed", "model"],
            ["mlp", "model"],
            ["heads", "model"],
        ]
    )
    initialize_distributed: bool = False


@dataclass
class EvalConfig(BaseConfig):
    eval_every: int = 500
    max_batches: int = 8


@dataclass
class WandbConfig(BaseConfig):
    enabled: bool = False
    mode: str = "online"
    project: str = "spectral-transformer-jax"
    entity: Optional[str] = None
    dir: Optional[str] = None
    tags: list[str] = field(default_factory=list)


class PoolingType(StrEnum):
    cls = "cls"
    mean = "mean"


@dataclass
class VideoDataConfig(BaseConfig):
    dataset: str = "kinetics400"
    num_classes: int = 400
    num_frames: int = 16
    temporal_stride: int = 4
    image_size: int = 224
    patch_size: int = 16
    train_frames_path: str = ""
    train_label_path: str = ""
    val_frames_path: str = ""
    val_label_path: str = ""
    global_batch_size: int = 256
    microbatch_size: int = 32
    shuffle: bool = True
    seed: int = 0
    cache_size: int = 256


@dataclass
class VideoEvalConfig(BaseConfig):
    eval_every: int = 5


@dataclass
class VideoTrainConfig(BaseConfig):
    run_name: str = "video-ablation"
    seed: int = 0
    compute_dtype: str = "bf16"
    param_dtype: str = "fp32"
    optimizer_dtype: str = "fp32"
    remat: str = "full"
    max_epochs: int = 30
    log_every: int = 50
    pooling_type: PoolingType = PoolingType.mean
    label_smoothing: float = 0.1
    z_loss_multiplier: float = 0.0
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: VideoDataConfig = field(default_factory=VideoDataConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    eval: VideoEvalConfig = field(default_factory=VideoEvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @property
    def local_batch_size(self) -> int:
        return self.data.microbatch_size

    @property
    def gradient_accumulation_steps(self) -> int:
        if self.data.global_batch_size % self.data.microbatch_size != 0:
            raise ValueError("global_batch_size must be divisible by microbatch_size")
        return self.data.global_batch_size // self.data.microbatch_size


@dataclass
class TrainConfig(BaseConfig):
    run_name: str = "spectral-transformer-jax"
    seed: int = 0
    compute_dtype: str = "bf16"
    param_dtype: str = "fp32"
    optimizer_dtype: str = "fp32"
    remat: str = "none"
    max_steps: int = 1000
    log_every: int = 10
    z_loss_multiplier: float = 0.0
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @property
    def local_batch_size(self) -> int:
        return self.data.microbatch_size

    @property
    def gradient_accumulation_steps(self) -> int:
        if self.data.global_batch_size % self.data.microbatch_size != 0:
            raise ValueError("global_batch_size must be divisible by microbatch_size")
        return self.data.global_batch_size // self.data.microbatch_size


@dataclass
class VisionDataConfig(BaseConfig):
    dataset: str = "imagenet1k"
    image_size: int = 224
    patch_size: int = 16
    num_classes: int = 1000
    train_image_path: str = ""
    train_label_path: str = ""
    val_image_path: str = ""
    val_label_path: str = ""
    global_batch_size: int = 1024
    microbatch_size: int = 128
    shuffle: bool = True
    seed: int = 0
    cache_size: int = 256
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    mixup_switch_prob: float = 0.5
    three_augment: bool = False
    color_jitter: float = 0.0
    random_erasing: float = 0.0
    repeated_aug: int = 1


@dataclass
class VisionEvalConfig(BaseConfig):
    eval_every: int = 5


@dataclass
class VisionTrainConfig(BaseConfig):
    run_name: str = "vit-ablation"
    seed: int = 0
    compute_dtype: str = "bf16"
    param_dtype: str = "fp32"
    optimizer_dtype: str = "fp32"
    remat: str = "none"
    max_epochs: int = 300
    log_every: int = 50
    pooling_type: PoolingType = PoolingType.cls
    label_smoothing: float = 0.1
    loss_type: str = "ce"
    ema_decay: float = 0.0
    z_loss_multiplier: float = 0.0
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: VisionDataConfig = field(default_factory=VisionDataConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    eval: VisionEvalConfig = field(default_factory=VisionEvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @property
    def local_batch_size(self) -> int:
        return self.data.microbatch_size

    @property
    def gradient_accumulation_steps(self) -> int:
        if self.data.global_batch_size % self.data.microbatch_size != 0:
            raise ValueError("global_batch_size must be divisible by microbatch_size")
        return self.data.global_batch_size // self.data.microbatch_size
