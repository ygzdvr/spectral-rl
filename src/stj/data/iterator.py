from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from .memmap import MemMapSequenceDataset


@dataclass
class DeterministicShardedBatchIterator:
    dataset: MemMapSequenceDataset
    global_batch_size: int
    process_count: int
    process_index: int
    shuffle: bool = True
    seed: int = 0
    start_step: int = 0
    index_path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.global_batch_size % self.process_count != 0:
            raise ValueError("global_batch_size must be divisible by process_count")
        self.local_batch_size = self.global_batch_size // self.process_count

    def _epoch_order(self, epoch: int) -> np.ndarray:
        if self.index_path:
            index_file = Path(self.index_path).with_suffix(f".epoch{epoch}.npy")
            if index_file.exists():
                return np.load(index_file)
        order = np.arange(len(self.dataset), dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch)
            rng.shuffle(order)
        if self.index_path:
            index_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(index_file, order)
        return order

    def iter_batches(self, max_steps: int) -> Iterator[tuple[int, dict[str, np.ndarray], np.ndarray]]:
        dataset_size = len(self.dataset)
        for step in range(self.start_step, self.start_step + max_steps):
            global_start = step * self.global_batch_size
            epoch = global_start // dataset_size
            offset = global_start % dataset_size
            order = self._epoch_order(epoch)
            if offset + self.global_batch_size <= dataset_size:
                batch_indices = order[offset : offset + self.global_batch_size]
            else:
                remainder = dataset_size - offset
                next_order = self._epoch_order(epoch + 1)
                batch_indices = np.concatenate(
                    [order[offset:], next_order[: self.global_batch_size - remainder]],
                    axis=0,
                )
            local_start = self.process_index * self.local_batch_size
            local_end = (self.process_index + 1) * self.local_batch_size
            local_indices = batch_indices[local_start:local_end]
            examples = [self.dataset[int(i)] for i in local_indices]
            batch = {
                "input_ids": np.stack([example["input_ids"] for example in examples], axis=0),
                "labels": np.stack([example["labels"] for example in examples], axis=0),
            }
            if "document_ids" in examples[0]:
                batch["document_ids"] = np.stack([example["document_ids"] for example in examples], axis=0)
            yield step, batch, local_indices

