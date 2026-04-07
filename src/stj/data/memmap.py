from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class MemMapSequenceDataset:
    paths: list[str]
    sequence_length: int
    dtype: str = "uint16"
    ignore_index: int = -100
    document_paths: Optional[list[str]] = None
    loss_mask_paths: Optional[list[str]] = None

    def __post_init__(self) -> None:
        self.record_length = self.sequence_length + 1
        self.arrays = [self._open_array(path, self.record_length, self.dtype) for path in self.paths]
        self.doc_arrays = (
            [self._open_array(path, self.record_length, self.dtype) for path in self.document_paths]
            if self.document_paths
            else None
        )
        self.loss_mask_arrays = (
            [self._open_array(path, self.sequence_length, "uint8") for path in self.loss_mask_paths]
            if self.loss_mask_paths
            else None
        )
        self.offsets = []
        count = 0
        for array in self.arrays:
            self.offsets.append(count)
            count += len(array)
        self.offsets_array = np.asarray(self.offsets, dtype=np.int64)
        self.total_size = count

    def _open_array(self, path: str, record_length: int, dtype: str):
        path_obj = Path(path)
        itemsize = np.dtype(dtype).itemsize
        total_items = path_obj.stat().st_size // itemsize
        num_records = total_items // record_length
        if num_records == 0:
            raise ValueError(f"{path} contains no complete records for record_length={record_length}")
        return np.memmap(path, mode="r", dtype=dtype, shape=(num_records, record_length))

    def __len__(self) -> int:
        return self.total_size

    def _resolve(self, index: int) -> tuple[int, int]:
        if index < 0 or index >= self.total_size:
            raise IndexError(index)
        array_index = bisect.bisect_right(self.offsets, index) - 1
        if array_index < 0:
            raise IndexError(index)
        return array_index, index - self.offsets[array_index]

    def get_batch(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("indices must be a 1D array")
        if indices.size == 0:
            raise ValueError("indices must not be empty")
        if np.any(indices < 0) or np.any(indices >= self.total_size):
            raise IndexError("batch indices out of range")

        array_indices = np.searchsorted(self.offsets_array, indices, side="right") - 1
        local_indices = indices - self.offsets_array[array_indices]

        batch = {
            "input_ids": np.empty((indices.size, self.sequence_length), dtype=np.int32),
            "labels": np.empty((indices.size, self.sequence_length), dtype=np.int32),
        }
        if self.doc_arrays is not None:
            batch["document_ids"] = np.empty((indices.size, self.sequence_length), dtype=np.int32)
        if self.loss_mask_arrays is not None:
            batch["loss_mask"] = np.empty((indices.size, self.sequence_length), dtype=bool)

        for array_index in np.unique(array_indices):
            positions = np.flatnonzero(array_indices == array_index)
            records = np.asarray(self.arrays[array_index][local_indices[positions]], dtype=np.int32)
            batch["input_ids"][positions] = records[:, :-1]
            batch["labels"][positions] = records[:, 1:]
            if self.doc_arrays is not None:
                doc_records = np.asarray(self.doc_arrays[array_index][local_indices[positions]], dtype=np.int32)
                batch["document_ids"][positions] = doc_records[:, :-1]
            if self.loss_mask_arrays is not None:
                loss_mask = np.asarray(self.loss_mask_arrays[array_index][local_indices[positions]], dtype=bool)
                batch["loss_mask"][positions] = loss_mask
        return batch

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        batch = self.get_batch(np.asarray([index], dtype=np.int64))
        return {key: value[0] for key, value in batch.items()}
