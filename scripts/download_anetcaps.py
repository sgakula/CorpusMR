"""
Download ActivityNet Captions val split for benchmarking.

ActivityNet Captions: Dense-Captioning Events in Videos
Paper: https://arxiv.org/abs/1705.00754

Usage:
    python scripts/download_anetcaps.py --output data/benchmarks/anetcaps

Note: ActivityNet videos are from YouTube. Downloads may fail on cloud servers
due to bot detection. Download locally and sync via S3 if needed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path


# HuggingFace dataset: friedrichor/ActivityNet_Captions
# Fields: video_id, timestamps (list of [start, end]), sentences (list of str)
HF_DATASET = "friedrichor/ActivityNet_Captions"
HF_SPLIT = "val1"

# Fallback URL (often 404 but kept for reference)
ANNOTATIONS_URL = "https://raw.githubusercontent.com/ranjaykrishna/densevid_eval/master/data/val_1.json"


def download_annotations(output_dir: Path) -> Path:
    ann_path = output_dir / "val_1.json"
    if ann_path.exists():
        print(f"Annotations already exist: {ann_path}")
        return ann_path

    # Primary: HuggingFace (reliable)
    try:
        from datasets import load_dataset
        print(f"Loading annotations from HuggingFace ({HF_DATASET})...")
        ds = load_dataset(HF_DATASET, split=HF_SPLIT)
        data = {}
        for row in ds:
            vid = row["video_id"]
            if vid not in data:
                data[vid] = {"sentences": [], "timestamps": []}
            for sent, ts in zip(row["sentences"], row["timestamps"]):
                data[vid]["sentences"].append(sent)
                data[vid]["timestamps"].append(ts)
        with open(ann_path, "w") as f:
            json.dump(data, f)
        print(f"Saved {len(data)} videos → {ann_path}")
        return ann_path
    except ImportError:
        print("  datasets not installed, trying HTTP fallback (pip install datasets)")
    except Exception as e:
        print(f"  HuggingFace failed: {e}")

    # Fallback: direct URL
    try:
        print("Trying HTTP fallback...")
        urllib.request.urlretrieve(ANNOTATIONS_URL, str(ann_path))
        print(f"Saved to {ann_path}")
        return ann_path
    except Exception as e:
        print(f"  HTTP fallback failed: {e}")

    print("\nERROR: Could not download annotations.")
    print("Install datasets and retry: pip install datasets")
    raise SystemExit(1)


def parse_annotations(ann_path: Path) -> list[dict]:
    with open(ann_path) as f:
        data = json.load(f)

    entries = []
    for video_id, info in data.items():
        if not isinstance(info, dict):
            continue
        for sent, ts in zip(info.get("sentences", []), info.get("timestamps", [])):
            entries.append({
                "query": sent,
                "video_id": video_id,
                "gt_start": ts[0],
                "gt_end": ts[1],
            })
    return entries


def get_unique_videos(entries: list[dict]) -> list[str]:
    return sorted(set(e["video_id"] for e in entries))


def download_videos(video_ids: list[str], video_dir: Path, max_videos: int = 0):
    video_dir.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("ERROR: yt-dlp is required. Install with: pip install yt-dlp")
        return

    if max_videos > 0:
        video_ids = video_ids[:max_videos]

    total = len(video_ids)
    downloaded = 0
    skipped = 0
    failed = 0

    for i, vid in enumerate(video_ids):
        clean_vid = vid.lstrip("v_")
        existing = list(video_dir.glob(f"{vid}.*")) + list(video_dir.glob(f"{clean_vid}.*"))
        if existing:
            skipped += 1
            continue

        youtube_url = f"https://www.youtube.com/watch?v={clean_vid}"
        output_template = str(video_dir / f"{vid}.%(ext)s")

        print(f"[{i+1}/{total}] Downloading {vid}...")
        try:
            cmd = [
                "yt-dlp",
                "--extractor-args", "youtube:player_client=android,web",
                "-f", "best[height<=480][ext=mp4]/best[height<=480]/best[ext=mp4]/best",
                "--no-playlist",
                "--socket-timeout", "30",
                "--retries", "3",
                "-o", output_template,
            ]
            cookies_file = Path("cookies.txt")
            if cookies_file.exists():
                cmd += ["--cookies", str(cookies_file)]
            cmd.append(youtube_url)
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if result.returncode == 0:
                downloaded += 1
            else:
                stderr_short = result.stderr[:200].replace('\n', ' ')
                print(f"  FAILED: {stderr_short}")
                failed += 1
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT: {vid}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed += 1

    print(f"\nDownload summary: {downloaded} new, {skipped} already existed, {failed} failed")
    total_files = len(list(video_dir.iterdir())) if video_dir.exists() else 0
    print(f"Total videos in {video_dir}: {total_files}")


def create_summary(ann_path: Path, video_dir: Path):
    entries = parse_annotations(ann_path)
    video_ids = get_unique_videos(entries)
    available = set()
    if video_dir.exists():
        for f in video_dir.iterdir():
            available.add(f.stem)

    matched = [vid for vid in video_ids if vid in available]
    total_queries = sum(1 for e in entries if e["video_id"] in available)

    print(f"\n{'='*50}")
    print(f"ActivityNet Captions Val Split Summary")
    print(f"{'='*50}")
    print(f"  Total annotations:     {len(entries)}")
    print(f"  Unique videos needed:  {len(video_ids)}")
    print(f"  Videos available:      {len(matched)}")
    print(f"  Evaluable queries:     {total_queries}")
    print(f"  Missing videos:        {len(video_ids) - len(matched)}")
    print()
    print(f"  NOTE: ActivityNet videos are from YouTube.")
    print(f"  Download locally to avoid bot-blocking, then sync via S3.")
    print()
    print("  Evaluate: see README.md (Reproducing the paper)")


def main():
    parser = argparse.ArgumentParser(description="Download ActivityNet Captions val split")
    parser.add_argument("--output", type=str, default="data/benchmarks/anetcaps",
                        help="Output directory")
    parser.add_argument("--max-videos", type=int, default=0,
                        help="Max videos to download (0=all)")
    parser.add_argument("--skip-videos", action="store_true",
                        help="Only download annotations")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = output_dir / "videos"

    ann_path = download_annotations(output_dir)
    entries = parse_annotations(ann_path)
    video_ids = get_unique_videos(entries)

    print(f"\nActivityNet Captions val split: {len(entries)} annotations, {len(video_ids)} unique videos")

    if not args.skip_videos:
        download_videos(video_ids, video_dir, args.max_videos)

    create_summary(ann_path, video_dir)


if __name__ == "__main__":
    main()
