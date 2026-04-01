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


def test_memmap_batch_lookup_preserves_requested_order_across_shards(tmp_path: Path):
    shard_a = np.arange(3 * 5, dtype=np.uint16).reshape(3, 5)
    shard_b = np.arange(3 * 5, 6 * 5, dtype=np.uint16).reshape(3, 5)
    path_a = tmp_path / "train_a.bin"
    path_b = tmp_path / "train_b.bin"
    _write_memmap(path_a, shard_a)
    _write_memmap(path_b, shard_b)

    dataset = MemMapSequenceDataset([str(path_a), str(path_b)], sequence_length=4)
    batch = dataset.get_batch(np.asarray([4, 1, 5], dtype=np.int64))

    expected = np.vstack([shard_b[1], shard_a[1], shard_b[2]]).astype(np.int32)
    np.testing.assert_array_equal(batch["input_ids"], expected[:, :-1])
    np.testing.assert_array_equal(batch["labels"], expected[:, 1:])
