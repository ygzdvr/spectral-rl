#!/usr/bin/env python3
"""Preprocess Kinetics-400 videos into numpy memmap files.

Decodes videos, samples frames at a fixed temporal stride, resizes spatially,
and writes to memmap arrays suitable for VideoClassificationDataset.

Output format:
    {split}_frames.npy: (num_clips, T, cache_size, cache_size, 3) uint8
    {split}_labels.npy:  (num_clips,) int32

Usage:
    uv run python scripts/video/preprocess_kinetics.py \
        --src /path/to/kinetics400 \
        --dst /scratch/kinetics400/processed \
        --num-frames 16 --temporal-stride 4 --resize 256 --workers 8
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.progress import Progress

console = Console()


def _decode_video(args: tuple[str, int, int, int]) -> np.ndarray | None:
    """Decode a single video, sample frames, and resize.

    Returns (T, H, W, 3) uint8 or None on failure.
    """
    path_str, num_frames, temporal_stride, size = args
    try:
        import cv2
    except ImportError:
        raise ImportError("cv2 is required for video preprocessing: pip install opencv-python-headless")

    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    needed = num_frames * temporal_stride
    if total_frames < needed:
        # If video is too short, use smaller stride or repeat
        stride = max(1, total_frames // num_frames)
    else:
        stride = temporal_stride

    # Start from a position that centers the clip
    start = max(0, (total_frames - num_frames * stride) // 2)

    frames = []
    for i in range(num_frames):
        frame_idx = start + i * stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            # Repeat last frame if read fails
            if frames:
                frames.append(frames[-1].copy())
            else:
                cap.release()
                return None
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize shortest side to `size`, then center crop
            h, w = frame.shape[:2]
            if w < h:
                new_w = size
                new_h = int(h * size / w)
            else:
                new_h = size
                new_w = int(w * size / h)
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            # Center crop
            top = (new_h - size) // 2
            left = (new_w - size) // 2
            frame = frame[top : top + size, left : left + size]
            frames.append(frame)

    cap.release()

    if len(frames) < num_frames:
        # Pad with last frame
        while len(frames) < num_frames:
            frames.append(frames[-1].copy())

    return np.stack(frames, axis=0).astype(np.uint8)


def process_split(
    src_dir: Path,
    dst_dir: Path,
    split: str,
    num_frames: int,
    temporal_stride: int,
    size: int,
    workers: int,
) -> int:
    """Process one split into memmap files."""
    split_dir = src_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing directory: {split_dir}")

    # Collect video paths and class labels
    class_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    class_to_idx = {cls_dir.name: i for i, cls_dir in enumerate(class_dirs)}

    video_paths: list[str] = []
    labels: list[int] = []
    video_exts = {".mp4", ".avi", ".mkv", ".webm"}
    for cls_dir in class_dirs:
        idx = class_to_idx[cls_dir.name]
        for vid_path in sorted(cls_dir.iterdir()):
            if vid_path.suffix.lower() in video_exts:
                video_paths.append(str(vid_path))
                labels.append(idx)

    n = len(video_paths)
    console.log(f"[{split}] Found {n} videos in {len(class_dirs)} classes")

    dst_dir.mkdir(parents=True, exist_ok=True)
    frames_path = dst_dir / f"{split}_frames.npy"
    labels_path = dst_dir / f"{split}_labels.npy"

    # We'll collect valid clips first, then write to memmap
    # This avoids allocating the full array upfront for potentially missing videos
    valid_indices: list[int] = []
    valid_frames: list[np.ndarray] = []
    valid_labels: list[int] = []

    with Progress() as progress:
        task = progress.add_task(f"Decoding {split}...", total=n)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_decode_video, (path, num_frames, temporal_stride, size)): i
                for i, path in enumerate(video_paths)
            }
            for future in as_completed(futures):
                i = futures[future]
                try:
                    result = future.result()
                    if result is not None:
                        valid_indices.append(i)
                        valid_frames.append(result)
                        valid_labels.append(labels[i])
                    else:
                        console.log(f"[yellow]Warning: failed to decode video {i}")
                except Exception as e:
                    console.log(f"[yellow]Warning: error processing video {i}: {e}")
                progress.advance(task)

    # Sort by original index to maintain deterministic order
    sort_order = np.argsort(valid_indices)
    valid_count = len(valid_frames)
    console.log(f"[{split}] Successfully decoded {valid_count}/{n} videos")

    # Write to memmap
    frames_mm = np.lib.format.open_memmap(
        str(frames_path), mode="w+", dtype=np.uint8,
        shape=(valid_count, num_frames, size, size, 3),
    )
    labels_arr = np.empty(valid_count, dtype=np.int32)

    for out_idx, sort_idx in enumerate(sort_order):
        frames_mm[out_idx] = valid_frames[sort_idx]
        labels_arr[out_idx] = valid_labels[sort_idx]

    frames_mm.flush()
    np.save(labels_path, labels_arr)

    console.log(f"[{split}] Frames: {frames_path} — shape {frames_mm.shape}")
    console.log(f"[{split}] Labels: {labels_path} — shape {labels_arr.shape}")
    return valid_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Kinetics-400 into memmap")
    parser.add_argument("--src", type=str, required=True, help="Source Kinetics-400 directory")
    parser.add_argument("--dst", type=str, required=True, help="Destination for memmap files")
    parser.add_argument("--num-frames", type=int, default=16, help="Frames per clip")
    parser.add_argument("--temporal-stride", type=int, default=4, help="Stride between frames")
    parser.add_argument("--resize", type=int, default=256, help="Spatial resize")
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Splits to process")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    meta = {
        "num_frames": args.num_frames,
        "temporal_stride": args.temporal_stride,
        "resize": args.resize,
        "splits": {},
    }
    for split in args.splits:
        count = process_split(src, dst, split, args.num_frames, args.temporal_stride, args.resize, args.workers)
        meta["splits"][split] = {
            "count": count,
            "shape": [count, args.num_frames, args.resize, args.resize, 3],
        }

    # Save class mapping from train split
    train_dir = src / "train"
    if train_dir.is_dir():
        class_dirs = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
        meta["classes"] = class_dirs
        meta["num_classes"] = len(class_dirs)

    meta_path = dst / "meta.json"
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)
    console.log(f"Metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
