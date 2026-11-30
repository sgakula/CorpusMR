"""Search latency and index size as the collection grows (systems measurement, not accuracy; no Gemini calls).

The 96-video deployed index is too small to show scaling, so this builds indexes of 100 / 1,000 / 4,885 videos
from the human-written val_2 event descriptions (one event per description, with its timestamps) and times the
real CorpusMR search code on them: hybrid retrieval, rank fusion, cross-encoder rerank, and the follow-up
answer matched on the timeline. Gemini stages (query type, HyDE, boundaries) are switched off because their cost
does not depend on collection size; their latency is reported separately in the paper's latency table.

Each size runs in its own process (the embedded Qdrant path is read at import time).
Usage:  python scripts/scale_latency.py --out results/naacl/scale_latency.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "data/benchmarks/anetcaps/captions_zip/val_1.json"
V2 = ROOT / "data/benchmarks/anetcaps/captions_zip/val_2.json"


def child(n_videos: int, n_queries: int, qpath: str) -> dict:
    sys.path.insert(0, str(ROOT))
    from vcmr.config import settings
    from vcmr.ingestion.text_embedder import TextEmbedder
    from vcmr.indexing.qdrant_store import QdrantStore
    from vcmr.models import Event

    if not qpath:  # Qdrant server: start each size from empty collections
        from qdrant_client import QdrantClient
        cl = QdrantClient(url=settings.qdrant_url)
        for col in (settings.text_collection, settings.visual_collection):
            if cl.collection_exists(col):
                cl.delete_collection(col)
    v1 = json.loads(V1.read_text(encoding="utf-8"))
    v2 = json.loads(V2.read_text(encoding="utf-8"))
    vids = sorted(set(v1) & set(v2))
    random.Random(0).shuffle(vids)
    vids = vids[:n_videos]
    events = [Event(video_id=v, event_id=f"{v}_{i}", start_sec=float(min(ts)), end_sec=float(max(ts)), caption=s.strip())
              for v in vids for i, (ts, s) in enumerate(zip(v2[v]["timestamps"], v2[v]["sentences"]))]
    t0 = time.perf_counter()
    emb = TextEmbedder().embed_events(events)
    store = QdrantStore()
    store.upsert_events(events, emb)
    build_s = time.perf_counter() - t0

    from vcmr.retrieval.pipeline import RetrievalPipeline
    pipe = RetrievalPipeline()
    qs = []
    for v in vids:
        S = v1[v]["sentences"]
        for i in range(len(S)):
            if i > 0:
                qs.append((S[i].strip(), S[i - 1].strip(), "before"))
    random.Random(1).shuffle(qs)
    qs = qs[:n_queries]
    pipe.search(qs[0][0], top_k=5)  # warm-up (model load, caches)
    lat = {"query": [], "answer": []}
    stages = {"query": {}, "answer": {}}
    for q, a, rel in qs:
        for kind, kw in (("query", {}), ("answer", {"context": a, "relation": rel})):
            pipe._query_cache.clear()
            t = time.perf_counter()
            out = pipe.search(q, top_k=5, **kw)
            lat[kind].append(1000 * (time.perf_counter() - t))
            for k, ms in out.stage_ms.items():
                stages[kind].setdefault(k, []).append(ms)

    def pct(x, p):
        s = sorted(x)
        return round(s[min(len(s) - 1, int(p * len(s)))], 1)
    size = sum(f.stat().st_size for f in Path(qpath).rglob("*") if f.is_file()) if qpath else 0
    return {"videos": n_videos, "events": len(events), "queries": len(qs), "index_build_s": round(build_s, 1),
            "qdrant_mb": round(size / 2**20, 1) if qpath else None, "qdrant": "embedded" if qpath else "server", "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            "latency_ms": {k: {"p50": pct(v, .5), "p95": pct(v, .95)} for k, v in lat.items()},
            "stage_ms_p50": {k: {s: pct(v, .5) for s, v in d.items()} for k, d in stages.items()},
            "device": __import__("torch").cuda.get_device_name(0) if __import__("torch").cuda.is_available() else "cpu",
            "settings": {"top_k_text": settings.top_k_text, "rerank_keep": settings.rerank_stage1_keep}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="100,1000,4885")
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "results/naacl/scale_latency.json"))
    ap.add_argument("--child", type=int, default=0)
    ap.add_argument("--workdir", default=str(ROOT / "data/scale_tmp"))
    ap.add_argument("--server", default="", help="Qdrant server URL (as in docker-compose); default: embedded Qdrant")
    args = ap.parse_args()
    if args.child:
        qpath = os.environ.get("VCMR_QDRANT_PATH", "")
        print("RESULT " + json.dumps(child(args.child, args.queries, qpath)), flush=True)
        return
    rows = []
    for n in [int(x) for x in args.sizes.split(",")]:
        qpath = Path(args.workdir) / f"qdrant_{n}"
        shutil.rmtree(qpath, ignore_errors=True)
        env = {**os.environ, "VCMR_QDRANT_PATH": "" if args.server else str(qpath), "VCMR_GEMINI_API_KEY": "",
               **({"VCMR_QDRANT_URL": args.server} if args.server else {}),
               "VCMR_INTENT_CLASSIFICATION_ENABLED": "false", "VCMR_GATE_ENABLED": "false"}
        p = subprocess.run([sys.executable, __file__, "--child", str(n), "--queries", str(args.queries)],
                           env=env, capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if not line:
            sys.exit(f"size {n} failed:\n{p.stderr[-3000:]}")
        rows.append(json.loads(line[7:]))
        print(json.dumps(rows[-1]), flush=True)
        shutil.rmtree(qpath, ignore_errors=True)
    Path(args.out).write_text(json.dumps({"rows": rows, "note": __doc__.split("\n\n")[1]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
