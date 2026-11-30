"""Task 3: settle the deployed follow-up settings on a held-out DEV slice of the 96-video queries.

Split    20 of the indexed videos (seeded, by video so no video's queries straddle the split) form the dev
         slice; the rest are the test videos for scripts/eval_context.py --split test. The split is saved to
         --split-file and reused; it is never re-drawn if the file exists.
Sweep    one setting at a time around the current defaults, plus each turned off (the ablation):
           context_dense_floor  {0 (off), 0.30, 0.45, 0.60}
           context_score_floor  {off, 0.10, 0.20, 0.40}
           context_bm25_weight  {0 (off), 0.25, 0.50, 1.00}
         and context_decay_sec at --decay plus the other agent's 45 s, for reference.
Scoring  only the timeline condition depends on these settings. Ranking is scored on raw candidate bounds:
         grounding is stubbed out (it runs after ranking and does not depend on these settings), so the
         numbers are for comparing settings, not for reporting as deployed R@1.
Cost     every Gemini call (intent, decomposition, HyDE, ...) goes through vcmr.llm.generate, which is
         memoized here by its exact inputs, so each distinct call is paid once across the whole sweep.

Usage:  python scripts/tune_context.py --out results/naacl/context_tune_dev.json --decay 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vcmr import llm  # noqa: E402
from vcmr.config import settings  # noqa: E402
from vcmr.eval_metrics import compute_metrics  # noqa: E402
from vcmr.models import QueryResult  # noqa: E402

import eval_context  # noqa: E402

KNOBS = ("context_dense_floor", "context_score_floor", "context_bm25_weight", "context_decay_sec")
OFF_FLOOR = 1e-9  # "score floor off": only guards against division by zero


def memoize_llm():
    real, cache, stats = llm.generate, {}, {"calls": 0, "hits": 0}

    def generate(client, stage, contents, *a, **kw):
        key = json.dumps([stage, repr(contents), repr(a), sorted((k, repr(v)) for k, v in kw.items())])
        if key in cache:
            stats["hits"] += 1
            return cache[key]
        stats["calls"] += 1
        cache[key] = real(client, stage, contents, *a, **kw)
        return cache[key]
    llm.generate = generate
    # Modules that did `from vcmr.llm import generate` would bypass this; check they all use llm.generate.
    return stats


class RawGrounder:
    """Return each candidate's own event bounds (no Gemini)."""

    def ground(self, c, query=""):
        return QueryResult(video_id=c.video_id, start_sec=c.start_sec, end_sec=c.end_sec, confidence=c.score,
                           caption=c.caption)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="data/benchmarks/anetcaps/val_1.json")
    ap.add_argument("--split-file", default="results/naacl/context_split.json")
    ap.add_argument("--dev-videos", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decay", type=float, required=True, help="context_decay_sec for the sweep (from task 1)")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out", default="results/naacl/context_tune_dev.json")
    args = ap.parse_args()

    from vcmr.retrieval.pipeline import RetrievalPipeline

    stats = memoize_llm()
    settings.ask_margin_threshold = float("inf")
    pipe = RetrievalPipeline()
    pipe.grounder = RawGrounder()
    indexed = sorted(v["video_id"] for v in pipe.store.list_indexed_videos())

    split_path = Path(args.split_file)
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        assert set(split["dev"]) | set(split["test"]) == set(indexed), "split does not match the index"
    else:
        dev = sorted(random.Random(args.seed).sample(indexed, args.dev_videos))
        split = {"seed": args.seed, "dev": dev, "test": [v for v in indexed if v not in dev],
                 "note": "by video; dev used only by scripts/tune_context.py (task 3), test by eval_context.py --split test"}
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(split, indent=1), encoding="utf-8")
    queries = [q for q in eval_context.load_queries(Path(args.ann), set(split["dev"])) if q["context"]]
    print(f"dev: {len(split['dev'])} videos, {len(queries)} queries with an answer; test: {len(split['test'])} videos",
          flush=True)

    default = {k: getattr(settings, k) for k in KNOBS}
    default["context_decay_sec"] = args.decay
    grid = [("default", {})]
    for v in (0.0, 0.30, 0.60):
        grid.append((f"dense_floor={v}" + (" (off)" if v == 0 else ""), {"context_dense_floor": v}))
    for v in (OFF_FLOOR, 0.10, 0.40):
        grid.append(("score_floor=off" if v == OFF_FLOOR else f"score_floor={v}", {"context_score_floor": v}))
    for v in (0.0, 0.25, 1.0):
        grid.append((f"bm25_weight={v}" + (" (off)" if v == 0 else ""), {"context_bm25_weight": v}))
    if args.decay != 45.0:
        grid.append(("decay_sec=45 (other agent's value)", {"context_decay_sec": 45.0}))

    rows = []
    for name, over in grid:
        cfg = {**default, **over}
        for k, v in cfg.items():
            setattr(settings, k, v)
        pipe._query_cache.clear()  # the cache key does not include these settings
        t0 = time.time()
        recs = []
        for q in queries:
            r = eval_context.run_condition(pipe, q, "timeline", args.top_k, loc_ground=False)
            recs.append({**{k: q[k] for k in ("qid", "video_id", "gt_start", "gt_end")}, **r})
        m = compute_metrics(recs)
        row = {"name": name, "settings": cfg, "n": len(recs),
               **{k: m[k]["value"] for k in ("VR@1", "R@1_IoU=0.5", "R@1_IoU=0.3", "Loc@0.3", "Loc@0.5")},
               "per_query": {r["qid"]: [int(eval_context.video_hit_at_k(r, 1)), int(eval_context.loc_hit(r, .5))]
                             for r in recs}}
        rows.append(row)
        print(f"{name:38s} VR@1 {row['VR@1']:6.2f}  R@1/.5(raw) {row['R@1_IoU=0.5']:6.2f}  Loc@.3 {row['Loc@0.3']:6.2f}  "
              f"Loc@.5 {row['Loc@0.5']:6.2f}  ({time.time() - t0:.0f}s; gemini calls {stats['calls']}, cached {stats['hits']})",
              flush=True)
        for k, v in default.items():
            setattr(settings, k, v)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split_file": str(split_path), "n_dev_videos": len(split["dev"]), "n_queries": len(queries),
                               "decay_sec": args.decay, "rows": rows, "gemini": stats,
                               "stage_health": llm.stage_stats(),
                               "note": "raw candidate bounds (grounding stubbed); for comparing settings only"},
                              indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
