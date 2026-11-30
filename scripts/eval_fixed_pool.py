"""Fixed-pool control: does matching the answer's CONTENT against neighbouring events help, beyond the relation?

Review request: separate retrieval from reranking. For every test query this builds ONE candidate pool (the
deployed Timeline pool: union of the query-only and query+answer retrievals, cross-encoder scored with
query+answer, 20 candidates) and then ranks that same list in several ways, changing only how the answer is
used. Boundaries are grounded with the query alone and cached per candidate, so variants that rank the same
candidate first get the same span (the Gemini boundary step is not deterministic; caching removes that noise).

  pool_query     cross-encoder score of the query alone (the answer only shaped the pool)
  pool_append    cross-encoder score of query + answer (the pool's own order)
  pool_side      Timeline's formula with the neighbour term replaced by 1/0 "has an event on the asked side"
  pool_timeline  Timeline as deployed (neighbour term: the answer matched to events on the asked side)
  pool_shuffled  Timeline with another video's answer (same relation) in the neighbour term
  pool_reversed  Timeline with the correct answer but the opposite side

Also reports candidate recall: the right video / a candidate event with IoU >= 0.5 anywhere in the pool.
Usage:  python scripts/eval_fixed_pool.py --split-file results/naacl/context_split.json --split test \
            --out results/naacl/fixed_pool_96.json
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_context import load_queries, mcnemar_p, paired_ci  # noqa: E402
from vcmr import llm  # noqa: E402
from vcmr.config import settings  # noqa: E402
from vcmr.eval_metrics import compute_metrics, first_in_video, hit_at_k, iou, loc_hit, rank1_iou, video_hit_at_k  # noqa: E402

VARIANTS = ("pool_query", "pool_append", "pool_side", "pool_timeline", "pool_shuffled", "pool_reversed")


def shuffled_answers(queries: list[dict], seed: int) -> dict[str, str]:
    """For each query, the answer of a random query from a DIFFERENT video with the same relation."""
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for q in queries:
        by_rel[q["relation"]].append(q)
    out = {}
    for q in queries:
        pool = [o for o in by_rel[q["relation"]] if o["video_id"] != q["video_id"]]
        out[q["qid"]] = rng.choice(pool)["context"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="data/benchmarks/anetcaps/val_1.json")
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--distractors", action="store_true")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N queries only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vcmr.retrieval.pipeline import RetrievalPipeline
    pipe = RetrievalPipeline()
    indexed = {v["video_id"] for v in pipe.store.list_indexed_videos()}
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    sv = set(split["dev"]) | set(split["test"])
    assert (sv <= indexed) if args.distractors else (sv == indexed), "split does not match the index"
    queries = [q for q in load_queries(Path(args.ann), set(split[args.split])) if q["context"]]
    random.Random(args.seed).shuffle(queries)
    wrong = shuffled_answers(queries, args.seed)
    if args.limit:
        queries = queries[: args.limit]
    print(f"{len(indexed)} indexed videos, {len(queries)} queries", flush=True)

    ev_cache: dict[str, list[float]] = {}

    def has_side(c, rel):
        if c.video_id not in ev_cache:
            ev_cache[c.video_id] = [float(e.get("start_sec", 0.0)) for e in pipe.store.get_video_events(c.video_id)]
        s = ev_cache[c.video_id]
        return any(x < c.start_sec - 1e-3 for x in s) if rel == "before" else any(x > c.start_sec + 1e-3 for x in s)

    records = {v: [] for v in VARIANTS}
    pool_stats = []
    llm.stage_stats(reset=True)
    t_start = time.time()
    keep = ("qid", "video_id", "query", "gt_start", "gt_end", "context", "relation")
    for n, q in enumerate(queries, 1):
        intent = pipe.intent_classifier.classify(q["query"]) if settings.intent_classification_enabled else "hybrid"
        base, _ = pipe._retrieve_with_context(q["query"], q["context"], intent, timings={})
        a_scores = [c.score for c in base]
        gcache: dict[tuple, object] = {}

        def ground(c):
            k = (c.video_id, round(c.start_sec, 3), round(c.end_sec, 3))
            if k not in gcache:
                gcache[k] = pipe.ground_candidate(c, q["query"])
            return gcache[k]

        def fresh():
            cs = copy.deepcopy(base)
            for c, a in zip(cs, a_scores):
                c.score = a
            return cs

        ranked = {}
        qs = pipe.text_reranker.score(q["query"], base) if base else []
        ranked["pool_query"] = [c for _, c in sorted(zip(qs, fresh()), key=lambda t: -t[0])]
        ranked["pool_append"] = sorted(fresh(), key=lambda c: -c.score)
        if base:
            cs = fresh()
            ranked["pool_side"] = pipe._apply_context(q["query"], q["context"], q["relation"], cs, None, {},
                                                      side_override=[1.0 if has_side(c, q["relation"]) else 0.0 for c in cs])
            ranked["pool_timeline"] = pipe._apply_context(q["query"], q["context"], q["relation"], fresh(), None, {})
            ranked["pool_shuffled"] = pipe._apply_context(q["query"], wrong[q["qid"]], q["relation"], fresh(), None, {})
            rev = "after" if q["relation"] == "before" else "before"
            ranked["pool_reversed"] = pipe._apply_context(q["query"], q["context"], rev, fresh(), None, {})
        else:
            for v in VARIANTS[2:]:
                ranked[v] = []

        for v in VARIANTS:
            cands = ranked[v]
            top = cands[: args.top_k]
            grounded = list(pipe._executor.map(ground, top))
            preds = [{"video_id": g.video_id, "start_sec": g.start_sec, "end_sec": g.end_sec, "confidence": c.score}
                     for g, c in zip(grounded, top)]
            p = first_in_video(preds, q["video_id"])
            if p is not None:
                loc, src = {"start_sec": p["start_sec"], "end_sec": p["end_sec"]}, "topk"
            else:
                c = first_in_video(cands, q["video_id"])
                if c is None:
                    loc, src = None, "not_in_pool"
                else:
                    g = ground(c)
                    loc, src = {"start_sec": g.start_sec, "end_sec": g.end_sec}, "grounded_extra"
            records[v].append({**{k: q[k] for k in keep}, "predictions": preds, "loc_pred": loc, "loc_source": src,
                               **({"shuffled_answer": wrong[q["qid"]]} if v == "pool_shuffled" else {})})
        pool_stats.append({"qid": q["qid"], "video_id": q["video_id"], "pool_size": len(base),
                           "video_in_pool": any(c.video_id == q["video_id"] for c in base),
                           "event_iou50_in_pool": any(c.video_id == q["video_id"] and
                                                      iou(c.start_sec, c.end_sec, q["gt_start"], q["gt_end"]) >= .5 for c in base)})
        if n % 10 == 0 or n == len(queries):
            msg = "  ".join(f"{v[5:]} {100 * sum(hit_at_k(r, 1, .5) for r in records[v]) / n:.1f}" for v in VARIANTS)
            print(f"[{n}/{len(queries)}] R@1/.5: {msg}  ({time.time() - t_start:.0f}s)", flush=True)

    groups = [r["video_id"] for r in records["pool_timeline"]]
    col = lambda v, f: [float(f(r)) for r in records[v]]
    mets = {"VR@1": lambda r: video_hit_at_k(r, 1), "R@1_IoU=0.5": lambda r: hit_at_k(r, 1, .5),
            "mIoU": rank1_iou, "Loc@0.3": lambda r: loc_hit(r, .3), "Loc@0.5": lambda r: loc_hit(r, .5)}
    diffs = {}
    for b in VARIANTS:
        if b != "pool_timeline":
            diffs[f"pool_timeline-{b}"] = {m: paired_ci(col("pool_timeline", f), col(b, f), groups) for m, f in mets.items()}
            diffs[f"pool_timeline-{b}"]["mcnemar_p"] = {m: mcnemar_p(col("pool_timeline", mets[m]), col(b, mets[m]))
                                                        for m in ("R@1_IoU=0.5", "Loc@0.5")}
    diffs["pool_side-pool_append"] = {m: paired_ci(col("pool_side", f), col("pool_append", f), groups) for m, f in mets.items()}
    N = len(queries)
    report = {"n_queries": N, "n_videos": len(indexed), "split": args.split, "seed": args.seed,
              "conditions": {v: compute_metrics(records[v], ks=(1, 5)) for v in VARIANTS},
              "candidate_recall": {"video_in_pool": round(100 * sum(s["video_in_pool"] for s in pool_stats) / N, 2),
                                   "event_iou50_in_pool": round(100 * sum(s["event_iou50_in_pool"] for s in pool_stats) / N, 2),
                                   "median_pool_size": sorted(s["pool_size"] for s in pool_stats)[N // 2]},
              "paired_differences_pp": diffs, "stage_health": llm.stage_stats(),
              "note": __doc__.split("\n\n")[1]}
    Path(args.out).write_text(json.dumps({"report": report, "records": records, "pool_stats": pool_stats}, indent=1),
                              encoding="utf-8")
    for v in VARIANTS:
        m = report["conditions"][v]
        print(f"{v:14s} VR@1 {m['VR@1']['value']:6.2f}  R@1/.5 {m['R@1_IoU=0.5']['value']:6.2f}  Loc@.3 {m['Loc@0.3']['value']:6.2f}")
    print(json.dumps(report["candidate_recall"]), json.dumps({k: v["R@1_IoU=0.5"] for k, v in diffs.items()}))


if __name__ == "__main__":
    main()
