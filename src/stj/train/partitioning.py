from __future__ import annotations

import numpy as np
import jax
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from stj.config import PartitionConfig


def initialize_distributed(cfg: PartitionConfig) -> None:
    if not cfg.initialize_distributed or jax.process_count() > 1:
        return
    try:
        jax.distributed.initialize()
    except RuntimeError:
        pass


class Partitioner:
    def __init__(self, cfg: PartitionConfig):
        self.cfg = cfg
        mesh_shape = tuple(cfg.mesh_shape)
        total_requested = int(np.prod(mesh_shape))
        available = len(jax.devices())
        if total_requested <= 0 or total_requested > available:
            mesh_shape = (available, 1)
        if int(np.prod(mesh_shape)) != available:
            mesh_shape = (available, 1)
        devices = mesh_utils.create_device_mesh(mesh_shape)
        self.mesh = Mesh(devices, cfg.axis_names)
        self.data_parallel_size = int(self.mesh.shape["data"])
        self.batch_sharding = NamedSharding(self.mesh, PartitionSpec("data"))
        self.replicated = NamedSharding(self.mesh, PartitionSpec())

    def globalize_batch(self, batch: dict[str, np.ndarray]) -> dict[str, jax.Array]:
        with self.mesh:
            return {
                key: jax.make_array_from_process_local_data(self.batch_sharding, value)
                if value.ndim >= 1
                else jax.device_put(value, self.replicated)
                for key, value in batch.items()
            }
