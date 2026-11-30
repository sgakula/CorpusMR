"""Download only the Charades-STA test videos from the official Charades 480p zip (AI2), using HTTP range reads.

The zip is 16 GB; the 1,334 test videos are a small part of it, so we read the zip's central directory over HTTP
and fetch just those members. Writes data/benchmarks/charades_sta/videos/<id>.mp4 and prints DONE when finished.
Usage:  python scripts/download_charades_sta.py [--workers 8]
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"
ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "data/benchmarks/charades_sta/charades_sta_test.txt"
OUT = ROOT / "data/benchmarks/charades_sta/videos"


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url: str):
        self.url, self.pos, self.s = url, 0, requests.Session()
        self.size = int(self.s.head(url, timeout=60).headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ids = {l.split()[0] for l in ANN.read_text().splitlines() if l.strip()}
    OUT.mkdir(parents=True, exist_ok=True)
    infos = [i for i in zipfile.ZipFile(HttpFile(URL)).infolist()
             if i.filename.endswith(".mp4") and Path(i.filename).stem in ids]
    todo = [i for i in infos if not (OUT / f"{Path(i.filename).stem}.mp4").exists()]
    print(f"{len(infos)} test videos in zip ({sum(i.file_size for i in infos) / 1e9:.2f} GB), {len(todo)} to fetch", flush=True)

    def one(info):
        z = zipfile.ZipFile(HttpFile(URL))  # one handle per thread
        dst = OUT / f"{Path(info.filename).stem}.mp4"
        tmp = dst.with_suffix(".part")
        with z.open(info) as src, open(tmp, "wb") as f:
            shutil.copyfileobj(src, f, 8 << 20)
        tmp.rename(dst)

    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for _ in ex.map(one, todo):
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(todo)}", flush=True)
    missing = ids - {p.stem for p in OUT.glob("*.mp4")}
    print(f"DONE {len(ids) - len(missing)} videos, missing {len(missing)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
