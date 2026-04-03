#!/usr/bin/env python3
"""Preprocess ImageNet into numpy memmap files.

Supports two source formats:
  1. HuggingFace parquet files (from `download_imagenet.py --source huggingface`)
  2. Standard JPEG directory structure (train/n01440764/*.JPEG)

Resizes images to (size, size) and stores as uint8 memmap.

Usage:
    uv run python scripts/vision/preprocess.py \
        --src /scratch/gpfs/EHAZAN/tharuntk/imagenet/raw \
        --dst /scratch/gpfs/EHAZAN/tharuntk/imagenet/processed \
        --resize 256 --workers 16
"""
from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from rich.console import Console
from rich.progress import Progress

console = Console()

SPLIT_MAP = {"train": "train", "val": "validation"}


def _resize_image(img: Image.Image, size: int) -> np.ndarray:
    """Resize shortest side to size, then center crop to (size, size)."""
    w, h = img.size
    if w < h:
        new_w, new_h = size, int(h * size / w)
    else:
        new_h, new_w = size, int(w * size / h)
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return np.asarray(img, dtype=np.uint8)


def _load_and_resize_jpeg(args: tuple[str, int]) -> np.ndarray:
    """Load a JPEG file and resize."""
    path_str, size = args
    img = Image.open(path_str).convert("RGB")
    return _resize_image(img, size)


def _decode_and_resize(args: tuple[bytes, int]) -> np.ndarray:
    """Decode image bytes and resize."""
    img_bytes, size = args
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return _resize_image(img, size)


def _detect_format(src: Path) -> str:
    """Detect if source is parquet (HF) or JPEG directory format."""
    # Check for parquet files in data/ subdir
    data_dir = src / "download" / "data"
    if data_dir.is_dir() and any(data_dir.glob("*.parquet")):
        return "parquet"
    # Check for standard directory structure
    if (src / "train").is_dir():
        return "jpeg"
    raise FileNotFoundError(
        f"Could not detect format in {src}. Expected either "
        f"'{data_dir}' with .parquet files or '{src}/train' with class directories."
    )


def process_split_parquet(
    src_dir: Path, dst_dir: Path, split: str, size: int, workers: int
) -> tuple[int, int]:
    """Process a split from HuggingFace parquet files."""
    import pyarrow.parquet as pq

    data_dir = src_dir / "download" / "data"
    hf_split = SPLIT_MAP.get(split, split)
    parquet_files = sorted(data_dir.glob(f"{hf_split}-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found for split '{hf_split}' in {data_dir}")

    # First pass: count total rows
    total = 0
    for pf in parquet_files:
        total += pq.read_metadata(str(pf)).num_rows
    console.log(f"[{split}] Found {total} images in {len(parquet_files)} parquet files")

    # Create memmap files
    dst_dir.mkdir(parents=True, exist_ok=True)
    images_path = dst_dir / f"{split}_images.npy"
    labels_path = dst_dir / f"{split}_labels.npy"

    images_mm = np.lib.format.open_memmap(
        str(images_path), mode="w+", dtype=np.uint8, shape=(total, size, size, 3)
    )
    labels_arr = np.empty(total, dtype=np.int32)

    offset = 0
    num_classes = 0
    with Progress() as progress:
        task = progress.add_task(f"Processing {split}...", total=total)
        for pf in parquet_files:
            table = pq.read_table(str(pf))
            n_rows = table.num_rows
            # Extract labels
            for i in range(n_rows):
                lbl = table.column("label")[i].as_py()
                labels_arr[offset + i] = lbl
                num_classes = max(num_classes, lbl + 1)

            # Process images in parallel
            image_data = []
            for i in range(n_rows):
                img_bytes = table.column("image")[i]["bytes"].as_py()
                image_data.append((img_bytes, size))

            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_decode_and_resize, args): idx
                    for idx, args in enumerate(image_data)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        img = future.result()
                        images_mm[offset + idx] = img
                    except Exception as e:
                        console.log(f"[yellow]Warning: failed to process image {offset + idx}: {e}")
                        images_mm[offset + idx] = 0
                    progress.advance(task)

            offset += n_rows
            # Free memory
            del table, image_data

    images_mm.flush()
    np.save(labels_path, labels_arr)
    console.log(f"[{split}] Images saved to {images_path} — shape {images_mm.shape}")
    console.log(f"[{split}] Labels saved to {labels_path}")
    return total, num_classes


def process_split_jpeg(
    src_dir: Path, dst_dir: Path, split: str, size: int, workers: int
) -> tuple[int, int]:
    """Process a split from standard JPEG directory structure."""
    split_dir = src_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing directory: {split_dir}")

    class_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    class_to_idx = {cls_dir.name: i for i, cls_dir in enumerate(class_dirs)}

    image_paths: list[str] = []
    labels: list[int] = []
    for cls_dir in class_dirs:
        idx = class_to_idx[cls_dir.name]
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                image_paths.append(str(img_path))
                labels.append(idx)

    n = len(image_paths)
    console.log(f"[{split}] Found {n} images in {len(class_dirs)} classes")

    dst_dir.mkdir(parents=True, exist_ok=True)
    images_path = dst_dir / f"{split}_images.npy"
    labels_path = dst_dir / f"{split}_labels.npy"

    labels_arr = np.array(labels, dtype=np.int32)
    np.save(labels_path, labels_arr)

    images_mm = np.lib.format.open_memmap(
        str(images_path), mode="w+", dtype=np.uint8, shape=(n, size, size, 3)
    )

    with Progress() as progress:
        task = progress.add_task(f"Processing {split}...", total=n)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_load_and_resize_jpeg, (path, size)): i
                for i, path in enumerate(image_paths)
            }
            for future in as_completed(futures):
                i = futures[future]
                try:
                    img = future.result()
                    images_mm[i] = img
                except Exception as e:
                    console.log(f"[yellow]Warning: failed to process image {i}: {e}")
                    images_mm[i] = 0
                progress.advance(task)

    images_mm.flush()
    console.log(f"[{split}] Images saved to {images_path} — shape {images_mm.shape}")
    return n, len(class_dirs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ImageNet into memmap")
    parser.add_argument("--src", type=str, required=True, help="Source ImageNet directory")
    parser.add_argument("--dst", type=str, required=True, help="Destination directory for memmap files")
    parser.add_argument("--resize", type=int, default=256, help="Resize to this resolution")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Splits to process")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    fmt = _detect_format(src)
    console.log(f"Detected format: {fmt}")

    meta: dict = {"resize": args.resize, "format": fmt, "splits": {}}
    num_classes = 0

    for split in args.splits:
        if fmt == "parquet":
            n, nc = process_split_parquet(src, dst, split, args.resize, args.workers)
        else:
            n, nc = process_split_jpeg(src, dst, split, args.resize, args.workers)
        meta["splits"][split] = {"count": n, "shape": [n, args.resize, args.resize, 3]}
        num_classes = max(num_classes, nc)

    meta["num_classes"] = num_classes

    meta_path = dst / "meta.json"
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)
    console.log(f"Metadata saved to {meta_path}")
    console.log(f"Done! {num_classes} classes processed.")


if __name__ == "__main__":
    main()
