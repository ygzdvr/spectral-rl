from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import jax
import orbax.checkpoint as ocp
from flax import nnx

from stj.train.state import TrainLoopState


class OrbaxManager:
    def __init__(self, directory: str | Path, keep_last: int = 2):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.checkpointer = ocp.StandardCheckpointer()

    def latest_checkpoint(self) -> Path | None:
        checkpoints = sorted(
            path
            for path in self.directory.glob("step_*")
            if ".orbax-checkpoint-tmp" not in path.name and path.is_dir()
        )
        return checkpoints[-1] if checkpoints else None

    def save(self, *, step: int, model, optimizer, loop_state: TrainLoopState, config_dict: dict[str, Any]) -> Path:
        target = self.directory / f"step_{step:08d}"
        state = nnx.state((model, optimizer))
        payload = {
            "state": nnx.to_pure_dict(state),
            "runtime": loop_state.to_dict(),
        }
        self.checkpointer.save(str(target), payload, force=True)
        self.checkpointer.wait_until_finished()
        self._prune()
        return target

    def restore(self, *, path: str | Path, model, optimizer, loop_state: TrainLoopState) -> TrainLoopState:
        restored = self.checkpointer.restore(str(Path(path).expanduser().resolve()))
        state = nnx.state((model, optimizer))
        nnx.replace_by_pure_dict(state, restored["state"])
        nnx.update((model, optimizer), state)
        runtime = restored["runtime"]
        return loop_state.with_metadata(
            step=int(runtime["step"]),
            tokens_seen=int(runtime["tokens_seen"]),
            examples_seen=int(runtime["examples_seen"]),
            rng_key=runtime["rng_key"],
        )

    def _prune(self) -> None:
        checkpoints = sorted(
            path
            for path in self.directory.glob("step_*")
            if ".orbax-checkpoint-tmp" not in path.name and path.is_dir()
        )
        if len(checkpoints) <= self.keep_last:
            return
        for path in checkpoints[:-self.keep_last]:
            shutil.rmtree(path, ignore_errors=True)
