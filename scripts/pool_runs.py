"""Pool repeated deployed runs of the same conditions (Gemini stages are not deterministic, so runs differ).

Each query's outcome is averaged over the runs that contain the condition, then video-clustered bootstrap CIs are
computed on the averaged outcomes. Also reports each run separately and the run-to-run spread.

Usage:  python scripts/pool_runs.py results/naacl/context_96_v3.json results/naacl/context_96_hybrid.json \
            --out results/naacl/context_96_pooled.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vcmr.eval_metrics import clustered_bootstrap, hit_at_k, loc_hit, rank1_iou, video_hit_at_k  # noqa: E402

METRICS = {"VR@1": lambda r: video_hit_at_k(r, 1), "R@1_IoU=0.5": lambda r: hit_at_k(r, 1, .5),
           "R@1_IoU=0.7": lambda r: hit_at_k(r, 1, .7), "mIoU": rank1_iou,
           "Loc@0.3": lambda r: loc_hit(r, .3), "Loc@0.5": lambda r: loc_hit(r, .5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = [json.loads(Path(p).read_text(encoding="utf-8"))["records"] for p in args.runs]
    conds = sorted({c for R in runs for c in R})
    qids = None
    for R in runs:
        for c in R:
            ids = [r["qid"] for r in R[c]]
            qids = qids or sorted(ids)
            assert sorted(ids) == qids, "runs must cover the same queries"
    groups = {r["qid"]: r["video_id"] for R in runs for c in R for r in R[c]}
    g = [groups[q] for q in qids]

    def per_query(c):
        vals = {m: {q: [] for q in qids} for m in METRICS}
        for R in runs:
            if c in R:
                for r in R[c]:
                    for m, f in METRICS.items():
                        vals[m][r["qid"]].append(float(f(r)))
        return {m: [sum(v[q]) / len(v[q]) for q in qids] for m, v in vals.items()}, sum(c in R for R in runs)

    pooled, per_run = {}, {}
    cache = {}
    for c in conds:
        cache[c], k = per_query(c)
        pooled[c] = {"n_runs": k, **{m: round(100 * sum(v) / len(v), 2) for m, v in cache[c].items()}}
        per_run[c] = [{m: round(100 * sum(float(f(r)) for r in R[c]) / len(R[c]), 2) for m, f in METRICS.items()}
                      if c in R else None for R in runs]
    diffs = {}
    for a in conds:
        for b in conds:
            if a != b and (a == "timeline" or (a == "hybrid" and b != "timeline")):
                diffs[f"{a}-{b}"] = {m: [round(100 * (sum(cache[a][m]) - sum(cache[b][m])) / len(qids), 2),
                                         [round(100 * x, 2) for x in clustered_bootstrap(
                                             [x - y for x, y in zip(cache[a][m], cache[b][m])], g)]]
                                     for m in METRICS}
    out = {"runs": args.runs, "n_queries": len(qids), "pooled": pooled, "per_run": per_run, "pooled_diffs_pp": diffs}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for c in conds:
        print(f"{c:16s} runs={pooled[c]['n_runs']} " + " ".join(f"{m}={pooled[c][m]:.2f}" for m in METRICS))
    for k, v in diffs.items():
        print(k, {m: v[m] for m in ("VR@1", "R@1_IoU=0.5", "mIoU", "Loc@0.3")})


if __name__ == "__main__":
    main()
