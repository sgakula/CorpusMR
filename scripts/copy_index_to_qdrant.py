"""Copy an embedded (local-folder) Qdrant index to a Qdrant server, e.g. a Qdrant Cloud cluster for the hosted demo.

The target comes from VCMR_QDRANT_URL / VCMR_QDRANT_API_KEY (.env); the key is never printed. Copies both collections
(vcmr_events, vcmr_subclips) with their vectors and payloads, recreates the payload indexes the store expects, and
checks the point counts. Re-running replaces the target collections (--yes required).
Usage:  python scripts/copy_index_to_qdrant.py --from data/qdrant_naacl_1k --yes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vcmr.config import settings  # noqa: E402

BATCH = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="embedded Qdrant folder")
    ap.add_argument("--yes", action="store_true", help="replace the target collections")
    args = ap.parse_args()
    if not settings.qdrant_url:
        sys.exit("VCMR_QDRANT_URL is not set")
    src = QdrantClient(path=args.src)
    dst = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=120)
    print(f"target reachable ({len(dst.get_collections().collections)} collections there now)")
    for name in (settings.text_collection, settings.visual_collection):
        if not src.collection_exists(name):
            print(f"{name}: not in source, skipped"); continue
        info = src.get_collection(name)
        if dst.collection_exists(name):
            if not args.yes:
                sys.exit(f"{name} exists on the target; pass --yes to replace it")
            dst.delete_collection(name)
        dst.create_collection(name, vectors_config=info.config.params.vectors,
                              sparse_vectors_config=info.config.params.sparse_vectors)
        for field in ("video_id", "user_id"):
            dst.create_payload_index(name, field, field_schema="keyword")
        offset, n = None, 0
        while True:
            pts, offset = src.scroll(name, limit=BATCH, offset=offset, with_payload=True, with_vectors=True)
            if pts:
                dst.upsert(name, points=[{"id": p.id, "vector": p.vector, "payload": p.payload} for p in pts], wait=True)
                n += len(pts)
            if offset is None:
                break
        want, got = src.count(name).count, dst.count(name, exact=True).count
        print(f"{name}: copied {n}, source {want}, target {got} {'OK' if want == got else 'MISMATCH'}")
        if want != got:
            sys.exit(1)


if __name__ == "__main__":
    main()
