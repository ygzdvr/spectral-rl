#!/usr/bin/env python3
"""Download Kinetics-400 to a target directory using yt-dlp.

Downloads the official annotation CSVs from the kinetics-dataset GitHub repo,
then uses yt-dlp to fetch each YouTube clip and trim it to the labeled segment.

Requirements:
    yt-dlp must be installed and on PATH:
        pip install yt-dlp
        # or: uv tool install yt-dlp

Output structure:
    <dst>/
    ├── train/
    │   ├── abseiling/
    │   │   ├── <youtube_id>.mp4
    │   │   └── ...
    │   └── ...  (400 classes)
    └── val/
        └── ...

Usage:
    # Download all splits (slow — ~300k videos total)
    uv run python scripts/video/download_kinetics.py --dst /scratch/gpfs/EHAZAN/tharuntk/kinetics400

    # Download only val split (faster, ~20k videos, good for testing)
    uv run python scripts/video/download_kinetics.py \
        --dst /scratch/gpfs/EHAZAN/tharuntk/kinetics400 \
        --splits val

    # Limit to N videos per class (useful for small-scale testing)
    uv run python scripts/video/download_kinetics.py \
        --dst /scratch/gpfs/EHAZAN/tharuntk/kinetics400 \
        --max-per-class 10

    # Resume an interrupted download (skips already-downloaded files)
    uv run python scripts/video/download_kinetics.py \
        --dst /scratch/gpfs/EHAZAN/tharuntk/kinetics400 \
        --resume

After downloading, preprocess with:
    uv run python scripts/video/preprocess_kinetics.py \
        --src /scratch/gpfs/EHAZAN/tharuntk/kinetics400 \
        --dst /scratch/gpfs/EHAZAN/tharuntk/kinetics400_processed \
        --workers 8
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

console = Console()

# Official Kinetics-400 annotation CSVs hosted on the kinetics-dataset GitHub
_CSV_URLS: dict[str, str] = {
    "train": "https://s3.amazonaws.com/kinetics/400/annotations/train.csv",
    "val":   "https://s3.amazonaws.com/kinetics/400/annotations/val.csv",
    "test":  "https://s3.amazonaws.com/kinetics/400/annotations/test.csv",
}


# ---------------------------------------------------------------------------
# CSV fetching
# ---------------------------------------------------------------------------

def _fetch_csv(url: str) -> list[dict]:
    """Download a CSV from url and return list of row dicts."""
    console.log(f"Fetching annotation CSV: {url}")
    with urllib.request.urlopen(url, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    return list(reader)


def load_annotations(splits: list[str], cache_dir: Path) -> dict[str, list[dict]]:
    """Load or fetch Kinetics-400 annotation CSVs for the requested splits."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[dict]] = {}
    for split in splits:
        cache_path = cache_dir / f"{split}.csv"
        if cache_path.exists():
            console.log(f"Using cached annotations: {cache_path}")
            with cache_path.open() as f:
                result[split] = list(csv.DictReader(f))
        else:
            if split not in _CSV_URLS:
                raise ValueError(f"Unknown split '{split}'. Choose from: {list(_CSV_URLS)}")
            rows = _fetch_csv(_CSV_URLS[split])
            # Cache locally
            with cache_path.open("w", newline="") as f:
                if rows:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
            result[split] = rows
    return result


# ---------------------------------------------------------------------------
# Single-video download
# ---------------------------------------------------------------------------

def _sanitize_label(label: str) -> str:
    """Convert a Kinetics label string to a safe directory name."""
    return label.strip().replace(" ", "_").replace("/", "_").replace("'", "")


def _video_exists(out_path: Path) -> bool:
    """Return True if any video file with this stem already exists."""
    for ext in (".mp4", ".mkv", ".webm", ".avi"):
        if out_path.with_suffix(ext).exists():
            return True
    return False


def download_clip(
    youtube_id: str,
    time_start: int,
    time_end: int,
    out_path: Path,
    resolution: int = 256,
) -> tuple[str, bool, str]:
    """Download and trim a single YouTube clip with yt-dlp.

    Returns (youtube_id, success, error_message).
    """
    url = f"https://www.youtube.com/watch?v={youtube_id}"
    duration = time_end - time_start

    # yt-dlp command: download best video ≤ resolution, trim, re-encode to h264
    cmd = [
        "yt-dlp",
        "--quiet",
        "--no-warnings",
        "--format", f"bestvideo[height<={resolution}][ext=mp4]+bestaudio[ext=m4a]/best[height<={resolution}][ext=mp4]/best[height<={resolution}]/best",
        "--merge-output-format", "mp4",
        "--postprocessor-args", f"ffmpeg:-ss {time_start} -t {duration} -c:v libx264 -c:a aac -crf 23",
        "--output", str(out_path.with_suffix(".mp4")),
        url,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0 and _video_exists(out_path):
            return youtube_id, True, ""
        else:
            err = (result.stderr or result.stdout or "unknown error").strip().splitlines()[-1]
            return youtube_id, False, err
    except subprocess.TimeoutExpired:
        return youtube_id, False, "timeout"
    except Exception as e:
        return youtube_id, False, str(e)


# ---------------------------------------------------------------------------
# Split-level orchestration
# ---------------------------------------------------------------------------

def download_split(
    rows: list[dict],
    dst_dir: Path,
    split: str,
    workers: int,
    resume: bool,
    max_per_class: int | None,
    resolution: int,
) -> dict:
    """Download all clips for one split. Returns summary stats."""
    # Group by label so we can apply max_per_class
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        label = row.get("label", row.get("Label", ""))
        if not label:
            continue
        by_label[label].append(row)

    # Build the work list
    tasks: list[tuple[str, int, int, Path]] = []
    for label, label_rows in sorted(by_label.items()):
        safe_label = _sanitize_label(label)
        label_dir = dst_dir / safe_label
        label_dir.mkdir(parents=True, exist_ok=True)

        rows_to_use = label_rows if max_per_class is None else label_rows[:max_per_class]
        for row in rows_to_use:
            yt_id = row.get("youtube_id", row.get("YouTubeID", "")).strip()
            if not yt_id:
                continue
            try:
                t_start = int(float(row.get("time_start", row.get("timestart", 0))))
                t_end   = int(float(row.get("time_end",   row.get("timeend",   10))))
            except (ValueError, TypeError):
                continue
            out_path = label_dir / yt_id
            if resume and _video_exists(out_path):
                continue
            tasks.append((yt_id, t_start, t_end, out_path))

    total = len(tasks)
    console.log(f"[{split}] {total} clips to download ({len(by_label)} classes)")
    if total == 0:
        console.log(f"[{split}] Nothing to do (all already downloaded or annotations empty).")
        return {"split": split, "attempted": 0, "success": 0, "failed": 0}

    success_count = 0
    fail_count = 0
    failed_ids: list[str] = []

    progress = Progress(
        SpinnerColumn(),
        TextColumn(f"[bold]{split}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )

    with progress:
        task_id = progress.add_task(f"Downloading {split}", total=total)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(download_clip, yt_id, t_start, t_end, out_path, resolution): yt_id
                for yt_id, t_start, t_end, out_path in tasks
            }
            for future in as_completed(futures):
                yt_id, ok, err = future.result()
                if ok:
                    success_count += 1
                else:
                    fail_count += 1
                    failed_ids.append(f"{yt_id}: {err}")
                progress.advance(task_id)

    console.log(f"[{split}] Done — {success_count} succeeded, {fail_count} failed")
    return {
        "split": split,
        "attempted": total,
        "success": success_count,
        "failed": fail_count,
        "failed_ids": failed_ids[:100],  # cap logged failures
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Kinetics-400 using yt-dlp",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dst", type=str, default="/scratch/gpfs/EHAZAN/tharuntk/kinetics400",
        help="Destination root directory (default: /scratch/gpfs/EHAZAN/tharuntk/kinetics400)",
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val"],
        choices=["train", "val", "test"],
        help="Splits to download (default: train val)",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Parallel download workers (default: 8). "
             "Increase for faster downloads; yt-dlp itself is the bottleneck.",
    )
    parser.add_argument(
        "--resolution", type=int, default=256,
        help="Maximum video resolution / shortest side (default: 256). "
             "Matches the preprocess_kinetics.py --resize default.",
    )
    parser.add_argument(
        "--max-per-class", type=int, default=None,
        help="Cap on videos downloaded per class (useful for small-scale tests).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip clips whose output file already exists (safe to re-run).",
    )
    parser.add_argument(
        "--no-resume", dest="resume", action="store_false",
        help="Re-download even if file exists.",
    )
    parser.set_defaults(resume=True)
    args = parser.parse_args()

    # Check yt-dlp is available
    if not shutil.which("yt-dlp"):
        console.print(
            "[red]Error:[/red] yt-dlp not found on PATH.\n"
            "Install it with:  pip install yt-dlp\n"
            "or:               uv tool install yt-dlp"
        )
        sys.exit(1)

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    cache_dir = dst / ".annotations"

    console.log(f"Destination: {dst}")
    console.log(f"Splits: {args.splits}")
    console.log(f"Workers: {args.workers}")
    console.log(f"Resume: {args.resume}")
    if args.max_per_class:
        console.log(f"Max per class: {args.max_per_class}")

    # Load annotation CSVs
    annotations = load_annotations(args.splits, cache_dir)

    # Download each split
    summary: list[dict] = []
    for split in args.splits:
        rows = annotations[split]
        split_dst = dst / split
        stats = download_split(
            rows=rows,
            dst_dir=split_dst,
            split=split,
            workers=args.workers,
            resume=args.resume,
            max_per_class=args.max_per_class,
            resolution=args.resolution,
        )
        summary.append(stats)

    # Write summary
    summary_path = dst / "download_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    console.log(f"\nSummary written to {summary_path}")

    # Print next step
    console.print(
        "\n[bold green]Next step:[/bold green] preprocess the raw videos:\n\n"
        "  uv run python scripts/video/preprocess_kinetics.py \\\n"
        f"      --src {dst} \\\n"
        f"      --dst {dst.parent}/kinetics400_processed \\\n"
        "      --workers 8\n"
    )


if __name__ == "__main__":
    main()
