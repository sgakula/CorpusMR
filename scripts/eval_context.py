"""Evaluate the follow-up context question in the full CorpusMR pipeline (in-process, no HTTP).

Queries   ActivityNet Captions val_1 sentences for every indexed video.
Answer    The same annotator's neighbouring sentence: the previous one ("what happened just before?"),
          or the next one for a video's first sentence ("... just after?"). It is human-written and never
          seen by the index, which holds only Gemini captions. Annotators wrote these while watching,
          so this is an optimistic stand-in for an answer given from memory.

Conditions (every query runs through the whole pipeline):
  query     the query alone
  append    query and answer concatenated into one query (baseline: "just give it more words")
  timeline  query, with the answer matched against neighbouring events on the timeline (CorpusMR)
  ask@t     timeline when the system would offer the question (top-two video margin < t), else query

Extra conditions (--conditions), added after review:
  append_qloc      append's video ranking, but the moment inside each video is chosen by the cross-encoder score of
                   the QUERY alone and grounded with the query (the pilot's dev-selected append rule)
  append_qloc_rel  as append_qloc, restricted to events that have a neighbour on the asked side: it uses the
                   before/after relation but nothing from the answer's content (separates the position prior)
  fuse             Gemini rewrites query + answer into one description of the target moment, searched normally
  hybrid           append's video ranking; inside each video the moment is chosen in the timeline condition's order
                   (the answer matched on neighbours) and grounded with the query
  detail           the content-style clarification ("describe the moment in more detail"): the query plus the second
                   annotator's (val_2) description of the SAME moment (max-IoU val_2 event, IoU >= 0.5), appended
  detail_timeline  query + detail as the query, and the temporal answer matched on the timeline (both questions)
  Detail conditions restrict the run to queries that have such a val_2 event.
Answers (--answers): "adjacent" = the same annotator's neighbouring sentence; "val2" = the nearest val_2 event
on the asked side from the OTHER annotator (excluding events with IoU >= 0.5 with the target), only queries
that have one; "keywords" = the adjacent sentence cut to its 3 highest-IDF words (IDF over all val_2 events, the
same rule as scripts/pilot_human_index.py).

Loc@.3/.5 (localization given the video, as in scripts/pilot_human_index.py): the moment the system itself
ranks first inside the ground-truth video. If that video's first candidate is in the grounded top-k, its
grounded prediction is used; otherwise that one candidate is grounded with one extra call (--loc-ground, on by
default; --no-loc-ground uses its raw event bounds instead). If the video is not in the candidate pool at all,
the query counts as a localization miss.

Usage (the store must already be built, see scripts/ingest.py):
  set VCMR_QDRANT_PATH=data/qdrant_naacl
  python scripts/eval_context.py --ann data/benchmarks/anetcaps/val_1.json --out results/naacl/context_96.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vcmr import llm  # noqa: E402
from vcmr.config import settings  # noqa: E402
from vcmr.eval_metrics import compute_metrics, first_in_video, hit_at_k, loc_hit, rank1_iou, video_hit_at_k  # noqa: E402

SECRET_KEYS = ("key", "secret", "token", "password", "url", "anon")


FUSE_PROMPT = """A user is searching a video collection for one moment. Their description of the moment:
"{query}"
Asked what happened just {relation} that moment, they answered:
"{answer}"
Write one short search query (one sentence) that describes the moment they are looking for. Describe the moment
itself, not the {relation} event; use the answer only to make the description more specific.

Search query:"""


def val2_answers(queries: list[dict], val2_path: Path) -> list[dict]:
    """Replace each answer by the other annotator's nearest event on the asked side (never the target itself)."""
    from vcmr.eval_metrics import iou
    v2 = json.loads(val2_path.read_text(encoding="utf-8"))
    out = []
    for q in queries:
        if not q["relation"] or q["video_id"] not in v2:
            continue
        evs = [(min(ts), max(ts), s.strip()) for ts, s in zip(v2[q["video_id"]]["timestamps"], v2[q["video_id"]]["sentences"])
               if iou(min(ts), max(ts), q["gt_start"], q["gt_end"]) < 0.5]
        if q["relation"] == "before":
            side = [e for e in evs if e[0] < q["gt_start"] - 1e-3]
            pick = max(side, key=lambda e: e[0]) if side else None
        else:
            side = [e for e in evs if e[0] > q["gt_start"] + 1e-3]
            pick = min(side, key=lambda e: e[0]) if side else None
        if pick:
            out.append({**q, "context": pick[2], "answer_source": "val2", "answer_span": [pick[0], pick[1]]})
    return out


def keyword_answers(queries: list[dict], val2_path: Path) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pilot_human_index as P
    v2 = json.loads(val2_path.read_text(encoding="utf-8"))
    idx = P.Index(v2, sorted(v2))
    return [{**q, "context": idx.keywords(q["context"]) if q["context"] else None, "answer_source": "keywords"}
            for q in queries]


def attach_detail(queries: list[dict], val2_path: Path) -> list[dict]:
    """The second annotator's description of the same moment (max-IoU val_2 event, IoU >= 0.5); others dropped."""
    from vcmr.eval_metrics import iou
    v2 = json.loads(val2_path.read_text(encoding="utf-8"))
    out = []
    for q in queries:
        if q["video_id"] not in v2:
            continue
        best = max(((iou(min(ts), max(ts), q["gt_start"], q["gt_end"]), s.strip())
                    for ts, s in zip(v2[q["video_id"]]["timestamps"], v2[q["video_id"]]["sentences"])), default=(0, ""))
        if best[0] >= 0.5:
            out.append({**q, "detail": best[1], "detail_iou": round(best[0], 3)})
    return out


def load_queries(ann_path: Path, indexed: set[str]) -> list[dict]:
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    out = []
    for vid, info in data.items():
        if vid not in indexed:
            continue
        sents, stamps = info["sentences"], info["timestamps"]
        for i, (s, ts) in enumerate(zip(sents, stamps)):
            if "contexts" in info:  # precomputed answers (Charades-STA, scripts/make_charades_ann.py)
                ctx, rel = info["contexts"][i] or (None, None)
                if not ctx:
                    continue  # no non-overlapping neighbouring moment: not evaluated
            elif i > 0:
                ctx, rel = sents[i - 1].strip(), "before"
            elif len(sents) > 1:
                ctx, rel = sents[i + 1].strip(), "after"
            else:
                ctx, rel = None, None
            out.append({"qid": f"{vid}#{i}", "video_id": vid, "query": s.strip(), "gt_start": ts[0],
                        "gt_end": ts[1], "context": ctx, "relation": rel})
    return out


def _ground(pipe, c, text: str):
    """The pipeline's own boundary step (expanding when settings.ground_expand); plain grounder for test stubs."""
    f = getattr(pipe, "ground_candidate", None)
    return f(c, text) if f else pipe.grounder.ground(c, query=text)


def loc_prediction(pipe, out, preds: list[dict], gt_vid: str, ground_text: str, ground: bool) -> tuple[dict | None, str]:
    """The moment the system ranks first inside the ground-truth video, and where it came from."""
    p = first_in_video(preds, gt_vid)
    if p is not None:
        return {"start_sec": p["start_sec"], "end_sec": p["end_sec"]}, "topk"
    cand = first_in_video(out.candidates, gt_vid)
    if cand is None:
        return None, "not_in_pool"
    if ground:
        g = _ground(pipe, cand, ground_text)
        return {"start_sec": g.start_sec, "end_sec": g.end_sec}, "grounded_extra"
    return {"start_sec": cand.start_sec, "end_sec": cand.end_sec}, "raw_candidate"


def _fmt(pipe, out, text: str, q: dict, t0: float, top_k: int, loc_ground: bool, extra: dict | None = None) -> dict:
    preds = [{"video_id": r.video_id, "start_sec": r.start_sec, "end_sec": r.end_sec, "confidence": r.confidence}
             for r in out.results if not r.is_null]
    latency = round((time.perf_counter() - t0) * 1000, 1)
    loc, loc_src = loc_prediction(pipe, out, preds, q["video_id"], text, loc_ground)
    return {"predictions": preds, "stage_ms": out.stage_ms, "latency_ms": latency,
            "margin": (out.clarify or {}).get("margin"), "loc_pred": loc, "loc_source": loc_src, **(extra or {})}


def _has_side_neighbour(pipe, cache: dict, c, rel: str) -> bool:
    if c.video_id not in cache:
        cache[c.video_id] = [float(e.get("start_sec", 0.0)) for e in pipe.store.get_video_events(c.video_id)]
    starts = cache[c.video_id]
    return any(s < c.start_sec - 1e-3 for s in starts) if rel == "before" else any(s > c.start_sec + 1e-3 for s in starts)


def derive_qloc(pipe, q: dict, append_out, top_k: int, loc_ground: bool, use_relation: bool, ev_cache: dict) -> dict:
    """append's video ranking; inside each video the moment is chosen by the query-only cross-encoder score
    (optionally only among events with a neighbour on the asked side) and grounded with the query."""
    from types import SimpleNamespace
    t0 = time.perf_counter()
    cands = list(append_out.candidates)
    if not cands:
        return _fmt(pipe, SimpleNamespace(results=[], candidates=[], stage_ms={}, clarify=None), q["query"], q, t0, top_k, loc_ground)
    qs = pipe.text_reranker.score(q["query"], cands)
    score = {id(c): s for c, s in zip(cands, qs)}
    per_vid: dict[str, list] = defaultdict(list)
    for c in cands:
        per_vid[c.video_id].append(c)
    for v, cs in per_vid.items():
        if use_relation and q["context"] and q["relation"]:
            cs.sort(key=lambda c: (_has_side_neighbour(pipe, ev_cache, c, q["relation"]), score[id(c)]), reverse=True)
        else:
            cs.sort(key=lambda c: score[id(c)], reverse=True)
    nxt = {v: iter(cs) for v, cs in per_vid.items()}
    ranked = [next(nxt[c.video_id]) for c in cands]  # same video slots as append, re-ordered inside each video
    grounded = list(pipe._executor.map(lambda c: _ground(pipe, c, q["query"]), ranked[:top_k]))
    out = SimpleNamespace(results=grounded, candidates=ranked, stage_ms={}, clarify=append_out.clarify)
    return _fmt(pipe, out, q["query"], q, t0, top_k, loc_ground)


def derive_hybrid(pipe, q: dict, append_out, timeline_out, top_k: int, loc_ground: bool) -> dict:
    """append's video slots; inside each video, events in the timeline condition's order (then append's)."""
    from types import SimpleNamespace
    t0 = time.perf_counter()
    cands = list(append_out.candidates)
    if not cands or timeline_out is None:
        return _fmt(pipe, SimpleNamespace(results=[], candidates=cands, stage_ms={}, clarify=None), q["query"], q, t0, top_k, loc_ground)
    key = lambda c: (c.video_id, round(c.start_sec, 2))
    per_vid: dict[str, list] = defaultdict(list)
    seen = set()
    for c in list(timeline_out.candidates) + cands:
        if key(c) not in seen:
            seen.add(key(c))
            per_vid[c.video_id].append(c)
    nxt = {v: iter(cs) for v, cs in per_vid.items()}
    ranked = [next(nxt[c.video_id]) for c in cands]
    grounded = list(pipe._executor.map(lambda c: _ground(pipe, c, q["query"]), ranked[:top_k]))
    out = SimpleNamespace(results=grounded, candidates=ranked, stage_ms={}, clarify=append_out.clarify)
    return _fmt(pipe, out, q["query"], q, t0, top_k, loc_ground)


def fuse_text(pipe, q: dict) -> str:
    if not settings.gemini_api_key:
        return f"{q['query']} {q['context']}"
    prompt = FUSE_PROMPT.format(query=q["query"], answer=q["context"], relation=q["relation"])
    try:
        text = llm.generate(pipe.rewriter._get_client(), "fuse", [prompt], model=settings.rewriter_model,
                            max_output_tokens=120, temperature=0.0)
    except Exception:
        text = ""
    if not text:
        llm.record("fuse", "fallback")
        return f"{q['query']} {q['context']}"
    return text.strip().strip('"')


def run_condition(pipe, q: dict, cond: str, top_k: int, loc_ground: bool = True) -> dict:
    t0 = time.perf_counter()
    if cond == "detail_timeline" and not q["context"]:
        cond = "detail"
    if cond == "detail":
        text = f"{q['query']} {q['detail']}"
        out = pipe.search(text, top_k=top_k)
    elif cond == "query" or not q["context"]:
        text = q["query"]
        out = pipe.search(text, top_k=top_k)
    elif cond == "fuse":
        text = fuse_text(pipe, q)
        out = pipe.search(text, top_k=top_k)
        return _fmt(pipe, out, text, q, t0, top_k, loc_ground, {"fused_query": text})
    elif cond == "append":
        text = f"{q['query']} {q['context']}"
        out = pipe.search(text, top_k=top_k)
    elif cond == "detail_timeline":
        text = f"{q['query']} {q['detail']}"
        out = pipe.search(text, top_k=top_k, context=q["context"], relation=q["relation"])
    else:  # timeline
        text = q["query"]
        out = pipe.search(text, top_k=top_k, context=q["context"], relation=q["relation"])
    preds = [{"video_id": r.video_id, "start_sec": r.start_sec, "end_sec": r.end_sec, "confidence": r.confidence}
             for r in out.results if not r.is_null]
    latency = round((time.perf_counter() - t0) * 1000, 1)  # search only; the extra loc grounding is not latency
    loc, loc_src = loc_prediction(pipe, out, preds, q["video_id"], text, loc_ground)
    return {"predictions": preds, "stage_ms": out.stage_ms, "latency_ms": latency,
            "margin": (out.clarify or {}).get("margin"), "loc_pred": loc, "loc_source": loc_src}


def mcnemar_p(a: list[float], b: list[float]) -> float:
    """Exact two-sided McNemar (binomial) p-value for paired binary outcomes."""
    from math import comb
    w = sum(1 for x, y in zip(a, b) if x and not y)
    l_ = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + l_
    if n == 0:
        return 1.0
    k = min(w, l_)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def paired_ci(a: list[float], b: list[float], groups: list[str], n_boot: int = 2000, seed: int = 0):
    by = defaultdict(list)
    for x, y, g in zip(a, b, groups):
        by[g].append(x - y)
    keys = list(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        tot = cnt = 0.0
        for _ in keys:
            d = by[keys[rng.randrange(len(keys))]]
            tot += sum(d)
            cnt += len(d)
        stats.append(tot / cnt)
    import numpy as np
    mean = sum(x - y for x, y in zip(a, b)) / len(a)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return round(100 * mean, 2), [round(100 * float(lo), 2), round(100 * float(hi), 2)]


def pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="data/benchmarks/anetcaps/val_1.json")
    ap.add_argument("--out", default="results/naacl/context_eval.json")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N queries after shuffling (0=all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-file", default="", help="video split from scripts/tune_context.py (task 3)")
    ap.add_argument("--split", choices=("all", "dev", "test"), default="all",
                    help="evaluate only queries on these videos; the whole index is still searched")
    ap.add_argument("--conditions", default="query,append,timeline",
                    help="comma-separated: query, append, timeline, append_qloc, append_qloc_rel, fuse")
    ap.add_argument("--answers", choices=("adjacent", "val2", "keywords"), default="adjacent")
    ap.add_argument("--val2", default="data/benchmarks/anetcaps/captions_zip/val_2.json")
    ap.add_argument("--loc-ground", action=argparse.BooleanOptionalAction, default=True,
                    help="ground the ground-truth video's first candidate when it is outside the top-k "
                         "(one extra Gemini call for those queries) for Loc@.3/.5")
    ap.add_argument("--distractors", action="store_true",
                    help="the index may hold more videos than the split; they are searched as distractors only")
    ap.add_argument("--seed-records", default="", help="finished run of a prefix of the same queries to reuse")
    args = ap.parse_args()

    from vcmr.retrieval.pipeline import RetrievalPipeline

    # Always compute the top-two margin, so every ask threshold can be evaluated offline.
    settings.ask_margin_threshold = float("inf")
    pipe = RetrievalPipeline()
    indexed = {v["video_id"] for v in pipe.store.list_indexed_videos()}
    query_videos = indexed
    if args.split != "all":
        split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
        split_videos = set(split["dev"]) | set(split["test"])
        if args.distractors:  # extra indexed videos are searched but never queried
            assert split_videos <= indexed, "split videos missing from the index"
        else:
            assert split_videos == indexed, "split does not match the index"
        query_videos = set(split[args.split])
    queries = load_queries(Path(args.ann), query_videos)
    random.Random(args.seed).shuffle(queries)
    if args.answers == "val2":
        queries = val2_answers(queries, Path(args.val2))
    elif args.answers == "keywords":
        queries = keyword_answers(queries, Path(args.val2))
    if args.limit:
        queries = queries[: args.limit]
    print(f"{len(indexed)} indexed videos, {len(queries)} queries "
          f"({sum(1 for q in queries if q['context'])} with an answer available)", flush=True)

    conds = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    known = {"query", "append", "timeline", "append_qloc", "append_qloc_rel", "fuse", "hybrid", "detail", "detail_timeline"}
    assert set(conds) <= known, f"unknown conditions: {set(conds) - known}"
    assert not ({"append_qloc", "append_qloc_rel"} & set(conds)) or "append" in conds, "append_qloc* need append"
    assert "hybrid" not in conds or {"append", "timeline"} <= set(conds[:conds.index("hybrid")]), "hybrid needs append, timeline first"
    if {"detail", "detail_timeline"} & set(conds):
        queries = attach_detail(queries, Path(args.val2))
        print(f"{len(queries)} queries have a val_2 description of the same moment (detail answer)", flush=True)
    base = conds[0]
    cfg = {k: v for k, v in settings.model_dump().items() if not any(s in k.lower() for s in SECRET_KEYS)}
    meta = {"conds": list(conds), "answers": args.answers, "qids": [q["qid"] for q in queries],
            "config": json.loads(json.dumps(cfg, default=str))}
    records = {c: [] for c in conds}
    # Resume only an interrupted run of the SAME queries, conditions and settings; never a stale file.
    partial = Path(args.out).with_suffix(".partial.json")
    if partial.exists():
        saved = json.loads(partial.read_text(encoding="utf-8"))
        if saved.get("_meta") != meta:
            sys.exit(f"{partial} was written by a different run (queries, conditions or settings differ). "
                     f"Move it away or pick another --out; refusing to resume.")
        records = saved["records"]
        print(f"resuming: {len(records[base])} queries already done", flush=True)
    if args.seed_records and not records[base]:
        # Reuse a finished run of a PREFIX of these queries (same conditions and settings; only the spend cap may
        # differ), e.g. a --limit run extended to the full split, so its Gemini calls are not paid for twice.
        old = json.loads(Path(args.seed_records).read_text(encoding="utf-8"))
        ign = {"llm_budget_usd"}
        oc = {k: v for k, v in old["report"]["config"].items() if k not in ign}
        nc = {k: v for k, v in meta["config"].items() if k not in ign}
        assert oc == nc, f"settings differ: {sorted(k for k in set(oc) | set(nc) if oc.get(k) != nc.get(k))}"
        assert old["report"]["conditions_run"] == list(conds), "conditions differ"
        old_q = [r["qid"] for r in old["records"][base]]
        assert old_q == meta["qids"][: len(old_q)], "seed run is not a prefix of these queries"
        records = old["records"]
        print(f"seeded {len(old_q)} queries from {args.seed_records}", flush=True)
    done = {r["qid"] for r in records[base]}
    ev_cache: dict = {}
    llm.stage_stats(reset=True)
    t_start = time.time()
    todo = [q for q in queries if q["qid"] not in done]
    keep = ("qid", "video_id", "query", "gt_start", "gt_end", "context", "relation")
    for n, q in enumerate(todo, 1):
        append_out = None
        for c in conds:
            if c == "hybrid":
                if not q["context"]:
                    r = run_condition(pipe, q, "query", args.top_k, args.loc_ground)
                else:  # both searches are already in the pipeline's query cache: no new retrieval
                    a_out = pipe.search(f"{q['query']} {q['context']}", top_k=args.top_k)
                    t_out = pipe.search(q["query"], top_k=args.top_k, context=q["context"], relation=q["relation"])
                    r = derive_hybrid(pipe, q, a_out, t_out, args.top_k, args.loc_ground)
            elif c in ("append_qloc", "append_qloc_rel"):
                if append_out is None:
                    append_out = (pipe.search(q["query"], top_k=args.top_k) if not q["context"]
                                  else pipe.search(f"{q['query']} {q['context']}", top_k=args.top_k))
                r = derive_qloc(pipe, q, append_out, args.top_k, args.loc_ground, c == "append_qloc_rel", ev_cache)
            else:
                r = run_condition(pipe, q, c, args.top_k, args.loc_ground)
            records[c].append({**{k: q[k] for k in keep}, **({"detail": q["detail"]} if "detail" in q else {}), **r})
        if n % 10 == 0 or n == len(todo):
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps({"_meta": meta, "records": records}), encoding="utf-8")
            k = len(records[base])
            msg = "  ".join(f"{c} {100 * sum(hit_at_k(r, 1, .5) for r in records[c]) / k:.1f}" for c in conds)
            print(f"[{k}/{len(queries)}] R@1 IoU.5: {msg}  ({time.time() - t_start:.0f}s this run)", flush=True)

    groups = [r["video_id"] for r in records[base]]
    report: dict = {"n_queries": len(queries), "n_videos": len(indexed),
                    "n_query_videos": len({q["video_id"] for q in queries}), "split": args.split,
                    "split_file": args.split_file, "answers": args.answers, "conditions_run": list(conds), "conditions": {}}
    for c in conds:
        report["conditions"][c] = compute_metrics(records[c], ks=tuple(k for k in (1, 5, 10) if k <= args.top_k))
        src = defaultdict(int)
        for r in records[c]:
            src[r.get("loc_source", "missing")] += 1
        report["conditions"][c]["loc_source_counts"] = dict(src)
    report["loc_ground"] = args.loc_ground

    # Ask-only-when-unsure: answer directly unless the top-two video margin is below t.
    curve = []
    margins = ([r["margin"] if r["margin"] is not None else 1.0 for r in records["query"]]
               if {"query", "timeline"} <= set(conds) else [])
    for t in ((0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, float("inf")) if margins else ()):
        mixed = [records["timeline"][i] if margins[i] < t else records["query"][i] for i in range(len(margins))]
        curve.append({"threshold": t if t != float("inf") else "always", "ask_rate": round(100 * sum(m < t for m in margins) / len(margins), 1),
                      "R@1_IoU=0.5": round(100 * sum(hit_at_k(r, 1, .5) for r in mixed) / len(mixed), 2),
                      "VR@1": round(100 * sum(video_hit_at_k(r, 1) for r in mixed) / len(mixed), 2)})
    report["ask_curve"] = curve

    # Paired differences (video-clustered bootstrap)
    def col(c, f):
        return [float(f(r)) for r in records[c]]
    diffs = {}
    pairs = [("timeline", c) for c in conds if c != "timeline"] + [(c, "query") for c in conds if c not in ("query", "timeline")]
    pairs += [(c, "detail") for c in conds if "detail" in conds and c not in ("detail", "timeline", "query")]
    pairs += [("hybrid", c) for c in ("append", "append_qloc_rel") if "hybrid" in conds and c in conds]
    pairs = [(a, b) for a, b in pairs if a in conds and b in conds]
    for a, b in pairs:
        diffs[f"{a}-{b}"] = {
            "VR@1": paired_ci(col(a, lambda r: video_hit_at_k(r, 1)), col(b, lambda r: video_hit_at_k(r, 1)), groups),
            "R@1_IoU=0.5": paired_ci(col(a, lambda r: hit_at_k(r, 1, .5)), col(b, lambda r: hit_at_k(r, 1, .5)), groups),
            "R@5_IoU=0.5": paired_ci(col(a, lambda r: hit_at_k(r, 5, .5)), col(b, lambda r: hit_at_k(r, 5, .5)), groups),
            "mIoU": paired_ci(col(a, rank1_iou), col(b, rank1_iou), groups),
            **{f"Loc@{t}": paired_ci(col(a, lambda r, t=t: loc_hit(r, t)), col(b, lambda r, t=t: loc_hit(r, t)), groups)
               for t in (0.3, 0.5)},
            "mcnemar_p": {"VR@1": mcnemar_p(col(a, lambda r: video_hit_at_k(r, 1)), col(b, lambda r: video_hit_at_k(r, 1))),
                          "R@1_IoU=0.5": mcnemar_p(col(a, lambda r: hit_at_k(r, 1, .5)), col(b, lambda r: hit_at_k(r, 1, .5))),
                          "Loc@0.5": mcnemar_p(col(a, lambda r: loc_hit(r, .5)), col(b, lambda r: loc_hit(r, .5)))},
        }
    report["paired_differences_pp"] = diffs

    # Latency by stage (ms), query-only and timeline conditions
    lat = {}
    for c in conds:
        stages = defaultdict(list)
        for r in records[c]:
            for k, v in (r["stage_ms"] or {}).items():
                stages[k].append(v)
        lat[c] = {k: {"p50": pct(v, .5), "p95": pct(v, .95), "n": len(v)} for k, v in sorted(stages.items())}
    report["latency_ms_by_stage"] = lat
    report["stage_health"] = llm.stage_stats()
    report["config"] = {k: v for k, v in settings.model_dump().items()
                        if not any(s in k.lower() for s in SECRET_KEYS)}
    report["config"] = json.loads(json.dumps(report["config"], default=str))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"report": report, "records": records}, indent=1), encoding="utf-8")
    if partial.exists():
        partial.unlink()  # finished: a later run must never resume from it
    print(json.dumps({k: report[k] for k in ("n_queries", "n_videos", "ask_curve", "paired_differences_pp", "stage_health")}, indent=1))
    for c in conds:
        m = report["conditions"][c]
        print(f"{c:15s} VR@1 {m['VR@1']['value']:6.2f}  R@1/.5 {m['R@1_IoU=0.5']['value']:6.2f}  "
              f"R@1/.7 {m['R@1_IoU=0.7']['value']:6.2f}  R@5/.5 {m['R@5_IoU=0.5']['value']:6.2f}  mIoU {m['mIoU']['value']:6.2f}  "
              f"Loc@.3 {m['Loc@0.3']['value']:6.2f}  Loc@.5 {m['Loc@0.5']['value']:6.2f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
