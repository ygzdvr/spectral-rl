#!/usr/bin/env python3
"""Download ImageNet-1k to a target directory.

Supports two sources:
  - huggingface: Downloads from HuggingFace Hub (requires --hf-token and terms acceptance)
  - local: Verifies and symlinks an existing ImageNet directory

Usage:
    # HuggingFace download (run on login node with internet)
    uv run python scripts/vision/download_imagenet.py \
        --source huggingface --hf-token $HF_TOKEN \
        --dst /scratch/gpfs/EHAZAN/tharuntk/imagenet/raw

    # Local existing ImageNet
    uv run python scripts/vision/download_imagenet.py \
        --source local --src /path/to/imagenet \
        --dst /scratch/gpfs/EHAZAN/tharuntk/imagenet/raw --verify
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
from pathlib import Path

from rich.console import Console

console = Console()


EXPECTED_TRAIN_CLASSES = 1000
EXPECTED_TRAIN_IMAGES = 1_281_167
EXPECTED_VAL_IMAGES = 50_000


def verify_imagenet_dir(path: Path) -> dict[str, int]:
    """Verify ImageNet directory structure and return counts."""
    train_dir = path / "train"
    val_dir = path / "val"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing train directory: {train_dir}")
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Missing val directory: {val_dir}")

    train_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    val_classes = sorted(p.name for p in val_dir.iterdir() if p.is_dir())

    train_count = sum(
        1 for cls_dir in train_dir.iterdir() if cls_dir.is_dir()
        for f in cls_dir.iterdir() if f.suffix.lower() in {".jpeg", ".jpg", ".png"}
    )
    val_count = sum(
        1 for cls_dir in val_dir.iterdir() if cls_dir.is_dir()
        for f in cls_dir.iterdir() if f.suffix.lower() in {".jpeg", ".jpg", ".png"}
    )

    console.log(f"Train: {len(train_classes)} classes, {train_count} images")
    console.log(f"Val: {len(val_classes)} classes, {val_count} images")

    if len(train_classes) != EXPECTED_TRAIN_CLASSES:
        console.log(f"[yellow]Warning: expected {EXPECTED_TRAIN_CLASSES} train classes, got {len(train_classes)}")

    return {"train_classes": len(train_classes), "train_images": train_count, "val_images": val_count}


def download_huggingface(dst: Path, hf_token: str) -> None:
    """Download ImageNet-1k from HuggingFace Hub."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise RuntimeError("Install huggingface-hub: uv sync --extra vision")

    console.log("Downloading ImageNet-1k from HuggingFace Hub...")
    console.log("Make sure you have accepted the terms at https://huggingface.co/datasets/ILSVRC/imagenet-1k")

    cache_dir = dst / ".hf_cache"
    snapshot_path = snapshot_download(
        "ILSVRC/imagenet-1k",
        repo_type="dataset",
        token=hf_token,
        cache_dir=str(cache_dir),
        local_dir=str(dst / "download"),
    )

    download_dir = Path(snapshot_path) if snapshot_path != str(dst / "download") else dst / "download"
    console.log(f"Downloaded to: {download_dir}")

    # Extract tar files if present
    for split in ["train", "val"]:
        tar_candidates = list(download_dir.glob(f"*{split}*.tar*"))
        if tar_candidates:
            split_dir = dst / split
            split_dir.mkdir(parents=True, exist_ok=True)
            for tar_path in tar_candidates:
                console.log(f"Extracting {tar_path.name}...")
                with tarfile.open(tar_path, "r:*") as tar:
                    tar.extractall(path=str(split_dir))

    console.log("Download and extraction complete.")


def link_local(src: Path, dst: Path) -> None:
    """Symlink an existing ImageNet directory."""
    if dst.exists():
        console.log(f"Destination already exists: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(src.resolve()), str(dst))
    console.log(f"Symlinked {src} -> {dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download or link ImageNet-1k")
    parser.add_argument("--source", choices=["huggingface", "local"], required=True)
    parser.add_argument("--dst", type=str, required=True, help="Destination directory")
    parser.add_argument("--src", type=str, default=None, help="Source ImageNet dir (for --source local)")
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token")
    parser.add_argument("--verify", action="store_true", help="Verify directory structure after setup")
    args = parser.parse_args()

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    if args.source == "huggingface":
        if not args.hf_token:
            raise ValueError("--hf-token required for HuggingFace download")
        download_huggingface(dst, args.hf_token)
    elif args.source == "local":
        if not args.src:
            raise ValueError("--src required for local source")
        link_local(Path(args.src), dst)

    if args.verify or args.source == "local":
        counts = verify_imagenet_dir(dst)
        manifest = dst / "manifest.json"
        with manifest.open("w") as f:
            json.dump(counts, f, indent=2)
        console.log(f"Manifest written to {manifest}")


if __name__ == "__main__":
    main()
