from __future__ import annotations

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

    def __post_init__(self) -> None:
        self.record_length = self.sequence_length + 1
        self.arrays = [self._open_array(path) for path in self.paths]
        self.doc_arrays = [self._open_array(path) for path in self.document_paths] if self.document_paths else None
        self.offsets = []
        count = 0
        for array in self.arrays:
            self.offsets.append(count)
            count += len(array)
        self.total_size = count

    def _open_array(self, path: str):
        path_obj = Path(path)
        itemsize = np.dtype(self.dtype).itemsize
        total_items = path_obj.stat().st_size // itemsize
        num_records = total_items // self.record_length
        if num_records == 0:
            raise ValueError(f"{path} contains no complete records for record_length={self.record_length}")
        return np.memmap(path, mode="r", dtype=self.dtype, shape=(num_records, self.record_length))

    def __len__(self) -> int:
        return self.total_size

    def _resolve(self, index: int) -> tuple[int, int]:
        if index < 0 or index >= self.total_size:
            raise IndexError(index)
        for array_index, offset in reversed(list(enumerate(self.offsets))):
            if index >= offset:
                return array_index, index - offset
        raise IndexError(index)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        array_index, local_index = self._resolve(index)
        tokens = np.asarray(self.arrays[array_index][local_index], dtype=np.int32)
        item = {
            "input_ids": tokens[:-1],
            "labels": tokens[1:],
        }
        if self.doc_arrays is not None:
            doc_ids = np.asarray(self.doc_arrays[array_index][local_index][:-1], dtype=np.int32)
            item["document_ids"] = doc_ids
        return item

