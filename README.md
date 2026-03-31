# Spectral Transformer JAX

`spectral-transformer-jax` is a brand new JAX-only training stack for spectral transformer style language models.
It keeps the same broad control surface as the Torch codebase: attention/STU/Mamba block families, mixed block
types, remat and precision dials, optimizer and scheduler choices, deterministic memmap input order, checkpoint
resume, and an export path for later HF or vLLM-oriented inference work.

## What Is Implemented

- A JAX-native config system built on OmegaConf dataclasses.
- Flax NNX model modules for attention, STU, Mamba, and mixed blocks.
- A functional JAX training loop using `nnx.split`/`nnx.merge`, `jax.jit`, and `nnx.value_and_grad`.
- TPU-oriented sharding helpers based on `jax.distributed.initialize`, `Mesh`, `NamedSharding`, and
  `jax.make_array_from_process_local_data`.
- A deterministic memmap data iterator with restart-from-step semantics.
- Orbax checkpoint save and restore.
- A lightweight HF/PyTorch export bundle writer that emits flattened NumPy weights plus config metadata.

## Quickstart

```bash
cd spectral-transformer-jax
uv run --with ".[dev]" python scripts/train.py configs/tiny.yaml
```

To enable Weights & Biases logging, pass overrides such as `wandb.enabled=true wandb.mode=offline`.
Set `wandb.mode=online` for normal synced runs. WandB is initialized on process 0 only.

To point the trainer at real data, set `data.train_paths` and optionally `data.eval_paths` in your YAML config.
Each memmap file is expected to store fixed-length token records of size `max_sequence_length + 1`, so each row can
be split into `input_ids` and next-token `labels`.

## Layout

- `src/stj/config`: config schema and serialization helpers
- `src/stj/models`: OLMo-style JAX model, attention, STU, Mamba, and block composition
- `src/stj/train`: optimizer, scheduler, partitioning, loss, runtime state, and trainer loop
- `src/stj/data`: memmap datasets and deterministic sharded iterators
- `src/stj/checkpoint`: Orbax checkpoint manager
- `src/stj/export`: HF/PyTorch-oriented export bundle writer
- `scripts`: train, eval, export, and legacy import placeholder CLIs

## Notes

- This project is training-first. It does not pull over the existing Torch inference or post-training stack.
- The export path is intentionally edge-only and does not make Torch a runtime dependency.
- The mixed blocks preserve the same dials as the original repo, but the exact numerical implementation is clean-room
  JAX code rather than a line-by-line Torch port.
