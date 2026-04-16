"""Generate parameter-matched YAML configs for mechanistic probe experiments."""
from __future__ import annotations

import argparse
from pathlib import Path


TASKS = [
    "copy", "induction", "associative", "selective_copy", "needle",
    "counting", "parity", "state_tracking",
    "copy_count", "state_retrieve", "selective_parity",
    "pattern_completion", "mode", "sort", "reverse_copy", "short_associative",
    "compress", "interleave", "multi_induction", "longest_run",
    "noisy_copy", "threshold", "skip_induction",
    "running_max", "token_transition", "cumulative_sum", "multi_state_tracking",
]

MIXERS = {
    "attn": {
        "block_type": "attn",
        "attn_ratio": None,
        "stu_ratio": None,
        "mamba_ratio": None,
    },
    "stu": {
        "block_type": "stu",
        "attn_ratio": None,
        "stu_ratio": None,
        "mamba_ratio": None,
    },
    "mamba": {
        "block_type": "mamba",
        "attn_ratio": None,
        "stu_ratio": None,
        "mamba_ratio": None,
    },
    "attn_stu": {
        "block_type": "attn_stu",
        "attn_ratio": 6.0,
        "stu_ratio": 6.0,
        "mamba_ratio": None,
    },
    "attn_mamba": {
        "block_type": "attn_mamba",
        "attn_ratio": 6.0,
        "stu_ratio": None,
        "mamba_ratio": 6.0,
    },
    "stu_mamba": {
        "block_type": "stu_mamba",
        "attn_ratio": None,
        "stu_ratio": 6.0,
        "mamba_ratio": 6.0,
    },
    "attn_stu_mamba": {
        "block_type": "attn_stu_mamba",
        "attn_ratio": 4.0,
        "stu_ratio": 4.0,
        "mamba_ratio": 4.0,
    },
    "stu_sandwich": {
        "block_type": "stu_sandwich",
        "attn_ratio": None,
        "stu_ratio": None,
        "mamba_ratio": None,
    },
    "mlp_only": {
        "block_type": "mlp_only",
        "attn_ratio": None,
        "stu_ratio": None,
        "mamba_ratio": None,
    },
    "rnn": {
        "block_type": "rnn",
        "attn_ratio": None,
        "stu_ratio": None,
        "mamba_ratio": None,
    },
    "lstm": {
        "block_type": "lstm",
        "attn_ratio": None,
        "stu_ratio": None,
        "mamba_ratio": None,
    },
}

# Alternating-layer variants: each layer uses a single block type, cycling through
# the component types.  layer_block_types is built dynamically for n_layers.
ALTERNATING_MIXERS = {
    "alt_attn_stu": ["attn", "stu"],
    "alt_attn_mamba": ["attn", "mamba"],
    "alt_stu_mamba": ["stu", "mamba"],
    "alt_attn_stu_mamba": ["attn", "stu", "mamba"],
    "alt_attn_stu_sandwich": ["attn", "stu_sandwich"],
}

# Hand-tuned from parameter-count sweeps to keep all variants near the same budget.
PARAM_MATCHED_SCALES = {
    "small": {
        "attn": {"d_model": 64, "n_layers": 3, "n_heads": 4, "stu_num_eigh": 8, "mamba_d_state": 32},
        "stu": {"d_model": 68, "n_layers": 3, "n_heads": 4, "stu_num_eigh": 8, "mamba_d_state": 32},
        "mamba": {"d_model": 52, "n_layers": 3, "n_heads": 4, "stu_num_eigh": 8, "mamba_d_state": 32},
        "attn_stu": {"d_model": 56, "n_layers": 3, "n_heads": 4, "stu_num_eigh": 8, "mamba_d_state": 32},
        "attn_mamba": {"d_model": 52, "n_layers": 3, "n_heads": 4, "stu_num_eigh": 8, "mamba_d_state": 32},
        "stu_mamba": {"d_model": 52, "n_layers": 3, "n_heads": 4, "stu_num_eigh": 8, "mamba_d_state": 32},
        "attn_stu_mamba": {"d_model": 48, "n_layers": 3, "n_heads": 4, "stu_num_eigh": 8, "mamba_d_state": 32},
    },
    "medium": {
        "attn": {"d_model": 128, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "stu": {"d_model": 140, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "mamba": {"d_model": 100, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "attn_stu": {"d_model": 120, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "attn_mamba": {"d_model": 88, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "stu_mamba": {"d_model": 92, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "attn_stu_mamba": {"d_model": 88, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        # Alternating layers: each layer has only one mixer, so larger d_model
        # than mixed-head variants to approximate parameter matching.
        "alt_attn_stu": {"d_model": 128, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "alt_attn_mamba": {"d_model": 112, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "alt_stu_mamba": {"d_model": 116, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "alt_attn_stu_mamba": {"d_model": 120, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "stu_sandwich": {"d_model": 106, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "alt_attn_stu_sandwich": {"d_model": 116, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "mlp_only": {"d_model": 116, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "rnn": {"d_model": 140, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
        "lstm": {"d_model": 108, "n_layers": 6, "n_heads": 4, "stu_num_eigh": 16, "mamba_d_state": 64},
    },
    "large": {
        "attn": {"d_model": 192, "n_layers": 8, "n_heads": 8, "stu_num_eigh": 16, "mamba_d_state": 64},
        "stu": {"d_model": 208, "n_layers": 8, "n_heads": 8, "stu_num_eigh": 16, "mamba_d_state": 64},
        "mamba": {"d_model": 152, "n_layers": 8, "n_heads": 8, "stu_num_eigh": 16, "mamba_d_state": 64},
        "attn_stu": {"d_model": 168, "n_layers": 8, "n_heads": 8, "stu_num_eigh": 16, "mamba_d_state": 64},
        "attn_mamba": {"d_model": 128, "n_layers": 8, "n_heads": 8, "stu_num_eigh": 16, "mamba_d_state": 64},
        "stu_mamba": {"d_model": 136, "n_layers": 8, "n_heads": 8, "stu_num_eigh": 16, "mamba_d_state": 64},
        "attn_stu_mamba": {"d_model": 120, "n_layers": 8, "n_heads": 8, "stu_num_eigh": 16, "mamba_d_state": 64},
    },
}

CONFIG_TEMPLATE = """\
run_name: mech-{task}-{mixer}
seed: 42
compute_dtype: bf16
param_dtype: fp32
optimizer_dtype: fp32
remat: {remat}
max_steps: {max_steps}
log_every: 50

model:
  vocab_size: 64
  d_model: {d_model}
  n_layers: {n_layers}
  n_heads: {n_heads}
  max_sequence_length: {seq_len}
  mlp_ratio: 2.0
  block_type: {block_type}{layer_block_types}
  attn_ratio: {attn_ratio}
  stu_ratio: {stu_ratio}
  mamba_ratio: {mamba_ratio}
  rope: {rope}
  alibi: false
  sliding_window: null
  attention_dropout: 0.0
  residual_dropout: 0.0
  embedding_dropout: 0.0
  tie_embeddings: true
  stu_num_eigh: {stu_num_eigh}
  stu_use_hankel_L: false
  stu_use_approx: true
  mamba_d_state: {mamba_d_state}
  mamba_expand: 2
  mamba_d_conv: 4
  mamba_version: 1
  compute_dtype: bf16

optimizer:
  optimizer_type: adamw
  learning_rate: {learning_rate}
  weight_decay: 0.0
  max_grad_norm: 1.0

scheduler:
  scheduler_type: cosine
  warmup_steps: {warmup_steps}
  min_lr_ratio: 0.01

data:
  train_paths:
    - {data_dir}/{task}/train_raw.npy
  eval_paths:
    - {data_dir}/{task}/eval_raw.npy
  train_loss_mask_paths:
    - {data_dir}/{task}/train_loss_mask.npy
  eval_loss_mask_paths:
    - {data_dir}/{task}/eval_loss_mask.npy
  global_batch_size: {global_batch_size}
  microbatch_size: {microbatch_size}
  shuffle: true
  seed: 42
  memmap_dtype: uint16
  save_data_indices: false
  ignore_index: 0

checkpoint:
  save_dir: {run_dir}/checkpoints/mech-{task}-{mixer}
  save_every: {save_every}
  keep_last: 2

partition:
  mesh_shape: [1, 1]
  axis_names: [data, model]

eval:
  eval_every: {eval_every}
  max_batches: {eval_batches}

wandb:
  enabled: false
  mode: offline
  dir: {run_dir}/wandb
  project: spectral-transformer-jax
  tags: [{task}, {mixer}, mechanistic, {scale}]
"""


def _fmt_ratio(value: float | None) -> str:
    return "1.0" if value is None else f"{value:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-probes")
    parser.add_argument("--run-dir", type=str, default="/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs")
    parser.add_argument("--config-dir", type=str, default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--scale", choices=sorted(PARAM_MATCHED_SCALES), default="medium")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--global-batch-size", type=int, default=128)
    parser.add_argument("--microbatch-size", type=int, default=128)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=20)
    args = parser.parse_args()

    config_dir = Path(args.config_dir) if args.config_dir else Path(__file__).resolve().parents[2] / "configs" / "mechanistic"
    config_dir.mkdir(parents=True, exist_ok=True)

    presets = PARAM_MATCHED_SCALES[args.scale]
    total = 0

    # Mixer types that combine STU and Mamba need gradient checkpointing
    # because both branches store large intermediates (FFT buffers + scan states).
    _REMAT_MIXERS = {"stu_mamba", "attn_stu_mamba", "alt_stu_mamba", "alt_attn_stu_mamba"}

    def _write_config(task, mixer_name, block_type, attn_ratio, stu_ratio, mamba_ratio, layer_block_types_str=""):
        nonlocal total
        dims = presets[mixer_name]
        remat = "full" if mixer_name in _REMAT_MIXERS else "none"
        content = CONFIG_TEMPLATE.format(
            task=task,
            mixer=mixer_name,
            scale=args.scale,
            block_type=block_type,
            layer_block_types=layer_block_types_str,
            attn_ratio=_fmt_ratio(attn_ratio),
            stu_ratio=_fmt_ratio(stu_ratio),
            mamba_ratio=_fmt_ratio(mamba_ratio),
            remat=remat,
            rope="true" if "attn" in mixer_name else "false",
            d_model=dims["d_model"],
            n_layers=dims["n_layers"],
            n_heads=dims["n_heads"],
            stu_num_eigh=dims["stu_num_eigh"],
            mamba_d_state=dims["mamba_d_state"],
            seq_len=args.seq_len,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            global_batch_size=args.global_batch_size,
            microbatch_size=args.microbatch_size,
            save_every=args.save_every,
            eval_every=args.eval_every,
            eval_batches=args.eval_batches,
            data_dir=args.data_dir,
            run_dir=args.run_dir,
        )
        out_path = config_dir / f"{task}-{mixer_name}.yaml"
        out_path.write_text(content)
        print(out_path)
        total += 1

    for task in TASKS:
        # Mixed-head configs
        for mixer_name, mixer_cfg in MIXERS.items():
            _write_config(task, mixer_name, mixer_cfg["block_type"],
                          mixer_cfg["attn_ratio"], mixer_cfg["stu_ratio"], mixer_cfg["mamba_ratio"])

        # Alternating-layer configs
        for mixer_name, cycle in ALTERNATING_MIXERS.items():
            n_layers = presets[mixer_name]["n_layers"]
            layer_types = [cycle[i % len(cycle)] for i in range(n_layers)]
            layer_str = "\n  layer_block_types: [" + ", ".join(layer_types) + "]"
            # Use the first component's block_type as the fallback
            _write_config(task, mixer_name, cycle[0], None, None, None, layer_str)

    print(f"\nGenerated {total} configs in {config_dir}")


if __name__ == "__main__":
    main()
