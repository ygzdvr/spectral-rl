"""Video classification dataset with memmap backend and NumPy augmentations.

Expects preprocessed memmap files:
  - frames: (num_clips, T, H, W, 3) uint8
  - labels: (num_clips,) int32

Augmentations are applied spatially-consistently across all frames in a clip.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(frames: np.ndarray, mean: np.ndarray = IMAGENET_MEAN, std: np.ndarray = IMAGENET_STD) -> np.ndarray:
    """Channel-wise normalization. frames: (..., H, W, 3) float32 in [0, 1]."""
    return (frames - mean) / std


def center_crop(image: np.ndarray, size: int) -> np.ndarray:
    """Center crop a single image (H, W, C) to (size, size, C)."""
    h, w = image.shape[:2]
    top = (h - size) // 2
    left = (w - size) // 2
    return image[top : top + size, left : left + size]


def _resize_numpy(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Nearest-neighbor resize. image: (H, W, C)."""
    h, w = image.shape[:2]
    if h == target_h and w == target_w:
        return image
    row_idx = np.linspace(0, h - 1, target_h).astype(int)
    col_idx = np.linspace(0, w - 1, target_w).astype(int)
    return image[np.ix_(row_idx, col_idx)]


def random_resized_crop_params(
    rng: np.random.Generator,
    h: int,
    w: int,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
) -> tuple[int, int, int, int]:
    """Get random crop parameters (top, left, crop_h, crop_w).

    Returns params that can be applied consistently across frames.
    """
    area = h * w
    for _ in range(10):
        target_area = rng.uniform(scale[0], scale[1]) * area
        log_ratio = (np.log(ratio[0]), np.log(ratio[1]))
        aspect = np.exp(rng.uniform(log_ratio[0], log_ratio[1]))
        crop_w = int(round(np.sqrt(target_area * aspect)))
        crop_h = int(round(np.sqrt(target_area / aspect)))
        if 0 < crop_w <= w and 0 < crop_h <= h:
            top = int(rng.integers(0, h - crop_h + 1))
            left = int(rng.integers(0, w - crop_w + 1))
            return top, left, crop_h, crop_w
    # Fallback: center crop to largest inscribed square
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    return top, left, side, side


def apply_spatial_crop(frame: np.ndarray, top: int, left: int, crop_h: int, crop_w: int, size: int) -> np.ndarray:
    """Crop and resize a single frame."""
    cropped = frame[top : top + crop_h, left : left + crop_w]
    return _resize_numpy(cropped, size, size)


@dataclass
class VideoClassificationDataset:
    """Memmap-backed video classification dataset.

    Compatible with DeterministicShardedBatchIterator via __len__ and get_batch.
    """

    frames_path: str
    label_path: str
    image_size: int = 224
    cache_size: int = 256
    train: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        self._frames: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None

    @property
    def frames(self) -> np.ndarray:
        if self._frames is None:
            self._frames = np.load(self.frames_path, mmap_mode="r")
        return self._frames

    @property
    def labels(self) -> np.ndarray:
        if self._labels is None:
            self._labels = np.load(self.label_path, mmap_mode="r")
        return self._labels

    def __len__(self) -> int:
        return len(self.labels)

    def get_batch(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        """Return augmented batch of video clips.

        Returns:
            {"frames": (B, T, H, W, 3) float32, "labels": (B,) int32}
        """
        raw_frames = self.frames[indices]  # (B, T, cache_H, cache_W, 3) uint8
        raw_labels = self.labels[indices].astype(np.int32)  # (B,)

        batch_size = len(indices)
        num_frames = raw_frames.shape[1]
        out = np.empty(
            (batch_size, num_frames, self.image_size, self.image_size, 3),
            dtype=np.float32,
        )

        batch_seed = self.seed + int(indices[0]) if len(indices) > 0 else self.seed
        rng = np.random.default_rng(batch_seed)

        for i in range(batch_size):
            clip = raw_frames[i]  # (T, H, W, 3)
            h, w = clip.shape[1], clip.shape[2]

            if self.train:
                # Get crop params once, apply to all frames
                top, left, crop_h, crop_w = random_resized_crop_params(rng, h, w)
                do_flip = rng.random() < 0.5
                for t in range(num_frames):
                    frame = apply_spatial_crop(clip[t], top, left, crop_h, crop_w, self.image_size)
                    if do_flip:
                        frame = frame[:, ::-1].copy()
                    out[i, t] = frame.astype(np.float32) / 255.0
            else:
                for t in range(num_frames):
                    out[i, t] = center_crop(clip[t], self.image_size).astype(np.float32) / 255.0

        out = normalize(out)
        return {"frames": out, "labels": raw_labels}


def make_synthetic_video_dataset(
    num_clips: int,
    num_frames: int,
    image_size: int,
    num_classes: int,
    *,
    seed: int = 0,
    train: bool = True,
) -> VideoClassificationDataset:
    """Create a synthetic in-memory video dataset for testing."""
    rng = np.random.default_rng(seed)
    frames = rng.integers(
        0, 256, size=(num_clips, num_frames, image_size, image_size, 3), dtype=np.uint8
    )
    labels = rng.integers(0, num_classes, size=(num_clips,), dtype=np.int32)

    dataset = VideoClassificationDataset.__new__(VideoClassificationDataset)
    dataset.frames_path = ""
    dataset.label_path = ""
    dataset.image_size = image_size
    dataset.cache_size = image_size
    dataset.train = train
    dataset.seed = seed
    dataset._frames = frames
    dataset._labels = labels
    return dataset
