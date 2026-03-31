from pathlib import Path

import numpy as np

from stj.data import DeterministicShardedBatchIterator, MemMapSequenceDataset


def _write_memmap(path: Path, array: np.ndarray) -> None:
    mmap = np.memmap(path, mode="w+", dtype=array.dtype, shape=array.shape)
    mmap[:] = array
    mmap.flush()


def test_iterator_is_deterministic(tmp_path: Path):
    tokens = np.arange(5 * 9, dtype=np.uint16).reshape(5, 9)
    path = tmp_path / "train.bin"
    _write_memmap(path, tokens)
    dataset = MemMapSequenceDataset([str(path)], sequence_length=8)
    iterator_a = DeterministicShardedBatchIterator(dataset, 2, 1, 0, seed=5)
    iterator_b = DeterministicShardedBatchIterator(dataset, 2, 1, 0, seed=5)
    batch_a = next(iterator_a.iter_batches(1))
    batch_b = next(iterator_b.iter_batches(1))
    np.testing.assert_array_equal(batch_a[1]["input_ids"], batch_b[1]["input_ids"])

