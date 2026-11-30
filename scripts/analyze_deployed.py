"""Extra analyses of a deployed-system result file (CPU only, no Gemini), added after critical review.

  whole_video     R@1/.5 if each condition returned its rank-1 video's full extent: shows how much of R@1 is
                  boundary quality rather than retrieval (ground-truth moments are long in ActivityNet)
  oracle_event    best IoU>=.5 achievable by any single indexed event of the ground-truth video: the ceiling
                  of event-level localization before boundary tightening
  shared_pool_loc Loc/.3, Loc/.5 only on queries where every condition has the ground-truth video in its
                  candidate pool (removes the pool-size effect from Loc)
  ask_curve       least-confident vs random asking (expected value), with a video-clustered CI of the gap
  concentration   how many videos the timeline-vs-baseline difference comes from; leave-top-k-videos-out

Usage:  python scripts/analyze_deployed.py results/naacl/context_96_v3.json --out results/naacl/context_96_v3_analysis.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vcmr.eval_metrics import clustered_bootstrap, hit_at_k, iou, loc_hit, video_hit_at_k  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--val1", default="data/benchmarks/anetcaps/captions_zip/val_1.json", help="for video durations")
    ap.add_argument("--segments", default="data/segments_naacl", help="indexed event spans (checkpoint files)")
    ap.add_argument("--baselines", default="append,append_qloc,append_qloc_rel,fuse,query")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    R = json.loads(Path(args.result).read_text(encoding="utf-8"))["records"]
    conds = list(R)
    v1 = json.loads(Path(args.val1).read_text(encoding="utf-8"))
    dur = {v: info["duration"] for v, info in v1.items()}
    spans = {}
    for f in Path(args.segments).glob("*.checkpoint.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        for e in d.get("events", []):
            spans.setdefault(e["video_id"], []).append((float(e["start_sec"]), float(e["end_sec"])))
    base = conds[0]
    n = len(R[base])
    groups = [r["video_id"] for r in R[base]]
    out: dict = {"result": args.result, "n": n, "conditions": conds}

    # Whole-video baseline and oracle event ceiling
    wv = {}
    for c in conds:
        hits = []
        for r in R[c]:
            p = r["predictions"][0] if r["predictions"] else None
            hits.append(bool(p) and p["video_id"] == r["video_id"]
                        and iou(0.0, dur[r["video_id"]], r["gt_start"], r["gt_end"]) >= .5)
        wv[c] = round(100 * sum(hits) / n, 2)
    out["whole_video_R@1_IoU=0.5"] = wv
    out["system_R@1_IoU=0.5"] = {c: round(100 * sum(hit_at_k(r, 1, .5) for r in R[c]) / n, 2) for c in conds}
    out["oracle_best_event_IoU>=0.5"] = round(100 * sum(
        any(iou(s, e, r["gt_start"], r["gt_end"]) >= .5 for s, e in spans.get(r["video_id"], [])) for r in R[base]) / n, 2)
    lens = [r["gt_end"] - r["gt_start"] for r in R[base]]
    out["gt_len_sec_median"] = round(float(np.median(lens)), 1)
    out["gt_frac_of_video_median"] = round(float(np.median([l / dur[r["video_id"]] for l, r in zip(lens, R[base])])), 3)
    out["pred_len_sec_median"] = {c: round(float(np.median([p["end_sec"] - p["start_sec"] for r in R[c] for p in r["predictions"][:1]])), 1)
                                  for c in conds}

    # "Play from here": rank-1 prediction in the right video whose START is within 5 s of the annotated start
    def start_hit(r, tol=5.0):
        p = r["predictions"][0] if r["predictions"] else None
        return bool(p) and p["video_id"] == r["video_id"] and abs(p["start_sec"] - r["gt_start"]) <= tol
    out["start_within_5s_R@1"] = {c: round(100 * sum(start_hit(r) for r in R[c]) / n, 2) for c in conds}
    out["start_within_5s_R@1_whole_video"] = {c: round(100 * sum(
        bool(r["predictions"]) and r["predictions"][0]["video_id"] == r["video_id"] and r["gt_start"] <= 5.0
        for r in R[c]) / n, 2) for c in conds}
    if "timeline" in conds:
        out["start_within_5s_ci_timeline_minus"] = {
            b: [round(100 * x, 2) for x in clustered_bootstrap(
                [float(start_hit(rt)) - float(start_hit(rb)) for rt, rb in zip(R["timeline"], R[b])], groups)]
            for b in conds if b != "timeline"}

    # Loc on the shared pool
    shared = [i for i in range(n) if all(R[c][i].get("loc_source") != "not_in_pool" for c in conds)]
    out["shared_pool"] = {"n": len(shared), **{c: {f"Loc@{t}": round(100 * sum(loc_hit(R[c][i], t) for i in shared) / len(shared), 2)
                                                    for t in (.3, .5)} for c in conds}}
    if "timeline" in conds:
        sg = [groups[i] for i in shared]
        out["shared_pool"]["ci_timeline_minus"] = {
            b: {f"Loc@{t}": [round(100 * x, 2) for x in clustered_bootstrap(
                [float(loc_hit(R["timeline"][i], t)) - float(loc_hit(R[b][i], t)) for i in shared], sg)] for t in (.3, .5)}
            for b in conds if b != "timeline"}

    # Ask curve vs random, with CI of the gap
    if {"query", "timeline"} <= set(conds):
        m = np.array([r["margin"] if r["margin"] is not None else 1.0 for r in R["query"]])
        q = np.array([hit_at_k(r, 1, .5) for r in R["query"]], float)
        t = np.array([hit_at_k(r, 1, .5) for r in R["timeline"]], float)
        order = np.argsort(m, kind="stable")
        curve = []
        for rate in (.05, .1, .2, .3, .5, .7):
            asked = np.zeros(n, bool)
            asked[order[: int(round(rate * n))]] = True
            gap = (asked.astype(float) - rate) * (t - q)
            lo, hi = clustered_bootstrap(gap.tolist(), groups)
            curve.append({"ask_rate": rate, "least_confident": round(100 * np.where(asked, t, q).mean(), 2),
                          "random_expected": round(100 * (rate * t + (1 - rate) * q).mean(), 2),
                          "gap_ci_pp": [round(100 * lo, 2), round(100 * hi, 2)],
                          "margin_threshold": round(float(m[order[max(0, int(round(rate * n)) - 1)]]), 4)})
        out["ask_curve"] = curve

    # Concentration of the timeline-minus-baseline difference
    if "timeline" in conds:
        conc = {}
        for b in [x for x in args.baselines.split(",") if x in conds]:
            d = defaultdict(float)
            for rt, rb in zip(R["timeline"], R[b]):
                d[rt["video_id"]] += float(hit_at_k(rt, 1, .5)) - float(hit_at_k(rb, 1, .5))
            tot = sum(d.values())
            top = sorted(d.values(), reverse=True)
            conc[b] = {"net_queries": int(round(tot)), "videos_nonzero": sum(1 for x in d.values() if x != 0),
                       "videos": len(d),
                       "leave_top_k_out_pp": {k: round(100 * (tot - sum(top[:k])) / n, 2) for k in (1, 2, 5)}}
        out["concentration_R@1_IoU=0.5"] = conc

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "ask_curve"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
