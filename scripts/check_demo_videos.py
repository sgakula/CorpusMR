"""Which videos of the hosted demo's index must be stored locally?

Lists every video in the Qdrant index (VCMR_QDRANT_URL / VCMR_QDRANT_API_KEY from .env), checks which are in --dir,
and which the playback fallback (the public Hugging Face copy of ActivityNet) can stream. Prints the videos that are
neither, which the host has to copy into --dir; writes the list to --out.
Usage:  python scripts/check_demo_videos.py --dir data/videos [--out missing_videos.txt]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vcmr.config import settings  # noqa: E402

MIRROR = "Alexyhzou/anet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/videos")
    ap.add_argument("--out", default="missing_videos.txt")
    args = ap.parse_args()
    client = (QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
              if settings.qdrant_url else QdrantClient(path=settings.qdrant_path))
    vids, offset = set(), None
    while True:
        pts, offset = client.scroll(settings.text_collection, limit=1000, offset=offset, with_payload=["video_id"])
        vids |= {p.payload["video_id"] for p in pts}
        if offset is None:
            break
    local = {p.stem for p in Path(args.dir).glob("*") if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov", ".avi")}
    mirror = {Path(s.rfilename).stem for s in HfApi().dataset_info(MIRROR).siblings if s.rfilename.endswith(".mp4")}
    missing = sorted(v for v in vids if v not in local and v not in mirror)
    print(f"{len(vids)} videos in the index: {len(vids & local)} local, {len((vids - local) & mirror)} streamed "
          f"from the mirror, {len(missing)} missing")
    Path(args.out).write_text("".join(v + "\n" for v in missing))
    if missing:
        print(f"copy these into {args.dir} (list in {args.out}): {', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")


if __name__ == "__main__":
    main()
