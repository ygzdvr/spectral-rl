"""Image classification dataset with memmap backend and NumPy augmentations."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(images: np.ndarray, mean: np.ndarray = IMAGENET_MEAN, std: np.ndarray = IMAGENET_STD) -> np.ndarray:
    """Channel-wise normalization. images: (B, H, W, 3) float32 in [0, 1]."""
    return (images - mean) / std


def center_crop(image: np.ndarray, size: int) -> np.ndarray:
    """Center crop a single image (H, W, C) to (size, size, C)."""
    h, w = image.shape[:2]
    top = (h - size) // 2
    left = (w - size) // 2
    return image[top : top + size, left : left + size]


def random_resized_crop(
    rng: np.random.Generator,
    image: np.ndarray,
    size: int,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
) -> np.ndarray:
    """Random resized crop for a single image (H, W, C) using NumPy."""
    h, w = image.shape[:2]
    area = h * w

    for _ in range(10):
        target_area = rng.uniform(scale[0], scale[1]) * area
        log_ratio = (np.log(ratio[0]), np.log(ratio[1]))
        aspect = np.exp(rng.uniform(log_ratio[0], log_ratio[1]))
        crop_w = int(round(np.sqrt(target_area * aspect)))
        crop_h = int(round(np.sqrt(target_area / aspect)))
        if 0 < crop_w <= w and 0 < crop_h <= h:
            top = rng.integers(0, h - crop_h + 1)
            left = rng.integers(0, w - crop_w + 1)
            cropped = image[top : top + crop_h, left : left + crop_w]
            return _resize_numpy(cropped, size, size)

    side = min(h, w)
    cropped = center_crop(image, side)
    return _resize_numpy(cropped, size, size)


def _resize_numpy(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Nearest-neighbor resize using NumPy."""
    h, w = image.shape[:2]
    if h == target_h and w == target_w:
        return image
    row_idx = np.linspace(0, h - 1, target_h).astype(int)
    col_idx = np.linspace(0, w - 1, target_w).astype(int)
    return image[np.ix_(row_idx, col_idx)]


def random_horizontal_flip(rng: np.random.Generator, image: np.ndarray, p: float = 0.5) -> np.ndarray:
    if rng.random() < p:
        return image[:, ::-1].copy()
    return image


# --- ViT-5 augmentations ---


def solarize(image: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Invert pixels above threshold. image: (H, W, C) uint8."""
    return np.where(image < threshold, image, 255 - image).astype(image.dtype)


def gaussian_blur(rng: np.random.Generator, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Simple box blur. image: (H, W, C) uint8."""
    # Pure numpy box filter (avoids scipy dependency)
    pad = kernel_size // 2
    h, w, c = image.shape
    padded = np.pad(image.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    # Cumsum-based box filter for efficiency
    out = np.zeros_like(image, dtype=np.float32)
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            out += padded[dy:dy + h, dx:dx + w]
    out /= kernel_size * kernel_size
    return np.clip(out, 0, 255).astype(image.dtype)


def color_jitter(rng: np.random.Generator, image: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """Random brightness/contrast. image: (H, W, C) float32 in [0,1]."""
    # Brightness
    image = image + rng.uniform(-strength, strength)
    # Contrast
    mean = image.mean()
    factor = rng.uniform(max(0.0, 1.0 - strength), 1.0 + strength)
    image = (image - mean) * factor + mean
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def three_augment(rng: np.random.Generator, image: np.ndarray) -> np.ndarray:
    """ViT-5 3-augment: random choice of grayscale, solarize, or gaussian blur. image: uint8."""
    choice = rng.integers(0, 3)
    if choice == 0:
        gray = np.mean(image, axis=-1, keepdims=True).astype(image.dtype)
        return np.broadcast_to(gray, image.shape).copy()
    elif choice == 1:
        return solarize(image)
    else:
        return gaussian_blur(rng, image)


def random_erasing(
    rng: np.random.Generator, image: np.ndarray, probability: float = 0.25,
    sl: float = 0.02, sh: float = 0.33,
) -> np.ndarray:
    """Random rectangular erasing. image: (H, W, C) float32 (normalized)."""
    if rng.random() >= probability:
        return image
    h, w = image.shape[:2]
    area = h * w
    for _ in range(10):
        target_area = rng.uniform(sl, sh) * area
        aspect = np.exp(rng.uniform(np.log(0.3), np.log(1.0 / 0.3)))
        rh = int(round(np.sqrt(target_area * aspect)))
        rw = int(round(np.sqrt(target_area / aspect)))
        if rh < h and rw < w:
            top = rng.integers(0, h - rh)
            left = rng.integers(0, w - rw)
            image = image.copy()
            image[top:top + rh, left:left + rw] = rng.standard_normal(
                (rh, rw, image.shape[2])
            ).astype(image.dtype)
            return image
    return image


# --- Batch-level augmentations ---


def mixup(
    rng: np.random.Generator, images: np.ndarray, labels: np.ndarray,
    alpha: float, num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-level mixup. Returns mixed images and soft labels (B, num_classes)."""
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
    batch_size = images.shape[0]
    indices = rng.permutation(batch_size)
    mixed_images = (lam * images + (1.0 - lam) * images[indices]).astype(images.dtype)
    labels_onehot = np.eye(num_classes, dtype=np.float32)[labels.astype(int)]
    mixed_labels = lam * labels_onehot + (1.0 - lam) * labels_onehot[indices]
    return mixed_images, mixed_labels


def cutmix(
    rng: np.random.Generator, images: np.ndarray, labels: np.ndarray,
    alpha: float, num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-level CutMix. Returns mixed images and soft labels."""
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
    batch_size = images.shape[0]
    indices = rng.permutation(batch_size)
    _, h, w, _ = images.shape

    cut_rat = np.sqrt(1.0 - lam)
    cut_h = int(h * cut_rat)
    cut_w = int(w * cut_rat)
    cy = rng.integers(0, h)
    cx = rng.integers(0, w)
    top = int(np.clip(cy - cut_h // 2, 0, h))
    bottom = int(np.clip(cy + cut_h // 2, 0, h))
    left = int(np.clip(cx - cut_w // 2, 0, w))
    right = int(np.clip(cx + cut_w // 2, 0, w))

    mixed_images = images.copy()
    mixed_images[:, top:bottom, left:right] = images[indices, top:bottom, left:right]
    lam_adjusted = 1.0 - float((bottom - top) * (right - left)) / float(h * w)

    labels_onehot = np.eye(num_classes, dtype=np.float32)[labels.astype(int)]
    mixed_labels = lam_adjusted * labels_onehot + (1.0 - lam_adjusted) * labels_onehot[indices]
    return mixed_images, mixed_labels


def mixup_cutmix(
    rng: np.random.Generator, images: np.ndarray, labels: np.ndarray,
    mixup_alpha: float, cutmix_alpha: float, switch_prob: float, num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly apply mixup or cutmix per batch."""
    if rng.random() < switch_prob and cutmix_alpha > 0:
        return cutmix(rng, images, labels, cutmix_alpha, num_classes)
    elif mixup_alpha > 0:
        return mixup(rng, images, labels, mixup_alpha, num_classes)
    return images, labels


@dataclass
class ImageClassificationDataset:
    """Memmap-backed image classification dataset."""

    image_path: str
    label_path: str
    image_size: int = 224
    cache_size: int = 256
    train: bool = True
    seed: int = 0
    three_augment_enabled: bool = False
    color_jitter_strength: float = 0.0
    random_erasing_prob: float = 0.0

    def __post_init__(self) -> None:
        self._images: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None

    @property
    def images(self) -> np.ndarray:
        if self._images is None:
            self._images = np.load(self.image_path, mmap_mode="r")
        return self._images

    @property
    def labels(self) -> np.ndarray:
        if self._labels is None:
            self._labels = np.load(self.label_path, mmap_mode="r")
        return self._labels

    def __len__(self) -> int:
        return len(self.labels)

    def get_batch(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        """Return augmented batch."""
        raw_images = self.images[indices]  # (B, cache_size, cache_size, 3) uint8
        raw_labels = self.labels[indices].astype(np.int32)  # (B,)

        batch_size = len(indices)
        out_images = np.empty((batch_size, self.image_size, self.image_size, 3), dtype=np.float32)

        batch_seed = self.seed + int(indices[0]) if len(indices) > 0 else self.seed
        rng = np.random.default_rng(batch_seed)

        for i in range(batch_size):
            img = raw_images[i]  # (cache_size, cache_size, 3) uint8
            if self.train:
                img = random_resized_crop(rng, img, self.image_size)
                img = random_horizontal_flip(rng, img)
                # ViT-5 3-augment (on uint8 before normalization)
                if self.three_augment_enabled:
                    img = three_augment(rng, img)
            else:
                img = center_crop(img, self.image_size)
            out_images[i] = img.astype(np.float32) / 255.0

        # Color jitter (on float [0,1] before normalization)
        if self.train and self.color_jitter_strength > 0:
            for i in range(batch_size):
                out_images[i] = color_jitter(rng, out_images[i], self.color_jitter_strength)

        out_images = normalize(out_images)

        # Random erasing (on normalized images)
        if self.train and self.random_erasing_prob > 0:
            for i in range(batch_size):
                out_images[i] = random_erasing(rng, out_images[i], self.random_erasing_prob)

        return {"images": out_images, "labels": raw_labels}


def make_synthetic_dataset(
    num_samples: int,
    image_size: int,
    num_classes: int,
    *,
    seed: int = 0,
    train: bool = True,
    three_augment: bool = False,
    color_jitter: float = 0.0,
    random_erasing: float = 0.0,
) -> ImageClassificationDataset:
    """Create a synthetic in-memory dataset for testing (no files needed)."""
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(num_samples, image_size, image_size, 3), dtype=np.uint8)
    labels = rng.integers(0, num_classes, size=(num_samples,), dtype=np.int32)

    dataset = ImageClassificationDataset.__new__(ImageClassificationDataset)
    dataset.image_path = ""
    dataset.label_path = ""
    dataset.image_size = image_size
    dataset.cache_size = image_size
    dataset.train = train
    dataset.seed = seed
    dataset.three_augment_enabled = three_augment
    dataset.color_jitter_strength = color_jitter
    dataset.random_erasing_prob = random_erasing
    dataset._images = images
    dataset._labels = labels
    return dataset
