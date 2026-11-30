"""Download extra ActivityNet Captions val videos to grow the deployed index with distractor videos.

YouTube blocks downloads from cloud servers, so the videos come from a Hugging Face copy of the ActivityNet videos
(dataset ``Alexyhzou/anet``; third-party upload of the original YouTube videos, no license stated). Only videos
with both val_1 and val_2 annotations are eligible, the 96 already-indexed videos are excluded, and the sample is
random with a fixed seed. The chosen IDs are written to results/naacl/distractor_videos.json.

Usage:  python scripts/download_anet_mirror.py --n 904 --out data/benchmarks/anetcaps/videos_extra
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
REPO = "Alexyhzou/anet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=904)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/benchmarks/anetcaps/videos_extra"))
    ap.add_argument("--have", default=str(ROOT / "data/benchmarks/anetcaps/videos"))
    ap.add_argument("--list", default=str(ROOT / "results/naacl/distractor_videos.json"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cap = ROOT / "data/benchmarks/anetcaps/captions_zip"
    v1 = json.loads((cap / "val_1.json").read_text(encoding="utf-8"))
    v2 = json.loads((cap / "val_2.json").read_text(encoding="utf-8"))
    have = {p.stem for p in Path(args.have).iterdir()}
    files = {s.rfilename: s.size for s in HfApi().dataset_info(REPO, files_metadata=True).siblings}
    mp4 = {f[:-4]: f for f in files if f.endswith(".mp4")}
    pool = sorted(v for v in set(v1) & set(v2) if v in mp4 and v not in have)
    random.Random(args.seed).shuffle(pool)
    pick = sorted(pool[: args.n])
    Path(args.list).write_text(json.dumps({"source": f"huggingface.co/datasets/{REPO}", "seed": args.seed,
                                           "eligible": len(pool), "videos": pick}, indent=1), encoding="utf-8")
    print(f"{len(pool)} eligible, downloading {len(pick)} ({sum(files[mp4[v]] or 0 for v in pick) / 1e9:.1f} GB)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out.parent / ".hf_cache"

    def one(v):
        dst = out / f"{v}.mp4"
        if dst.exists() and dst.stat().st_size == files[mp4[v]]:
            return v, True
        try:
            p = hf_hub_download(REPO, mp4[v], repo_type="dataset", cache_dir=str(cache))
            shutil.move(str(Path(p).resolve()), dst)
            return v, True
        except Exception as e:  # noqa: BLE001
            print(f"failed {v}: {e}", flush=True)
            return v, False

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (v, good) in enumerate(ex.map(one, pick), 1):
            ok += good
            if i % 50 == 0:
                print(f"[{i}/{len(pick)}] ok={ok}", flush=True)
    shutil.rmtree(cache, ignore_errors=True)
    print(f"DONE {ok}/{len(pick)}")


if __name__ == "__main__":
    main()
