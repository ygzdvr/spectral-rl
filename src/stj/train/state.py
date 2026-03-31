from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class TrainLoopState:
    nnx_state: Any
    rng_key: jax.Array
    step: jax.Array
    tokens_seen: jax.Array
    examples_seen: jax.Array

    @classmethod
    def create(cls, *, nnx_state: Any, seed: int) -> "TrainLoopState":
        return cls(
            nnx_state=nnx_state,
            rng_key=jax.random.PRNGKey(seed),
            step=jnp.array(0, dtype=jnp.int32),
            tokens_seen=jnp.array(0, dtype=jnp.int32),
            examples_seen=jnp.array(0, dtype=jnp.int32),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "step": int(self.step),
            "tokens_seen": int(self.tokens_seen),
            "examples_seen": int(self.examples_seen),
            "rng_key": [int(x) for x in jax.device_get(self.rng_key).tolist()],
        }

    def with_metadata(self, *, step: int, tokens_seen: int, examples_seen: int, rng_key) -> "TrainLoopState":
        return self.replace(
            step=jnp.array(step, dtype=jnp.int32),
            tokens_seen=jnp.array(tokens_seen, dtype=jnp.int32),
            examples_seen=jnp.array(examples_seen, dtype=jnp.int32),
            rng_key=jnp.asarray(rng_key, dtype=jnp.uint32),
        )
