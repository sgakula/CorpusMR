"""Ask policy as its own result (review v4, item 3): help/hurt counts of the answer, and the margin threshold
that a new collection can set WITHOUT labels (a percentile of first-turn margins for a target ask rate).

Usage:  python scripts/ask_policy.py results/naacl/context_96_expand.json results/naacl/context_1k_expand.json \
            --out results/naacl/ask_policy.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vcmr.eval_metrics import hit_at_k, video_hit_at_k  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {}
    for p in args.runs:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        R, rep = d["records"], d["report"]
        q, t = R["query"], R["timeline"]
        assert [r["qid"] for r in q] == [r["qid"] for r in t]
        n = len(q)
        res = {"n_queries": n, "n_videos": rep["n_videos"]}
        for name, f in (("R@1_IoU=0.5", lambda r: hit_at_k(r, 1, .5)), ("VR@1", lambda r: video_hit_at_k(r, 1))):
            helps = sum(1 for a, b in zip(q, t) if not f(a) and f(b))
            hurts = sum(1 for a, b in zip(q, t) if f(a) and not f(b))
            res[name] = {"answer_helps": helps, "answer_hurts": hurts, "helps_pct": round(100 * helps / n, 1),
                         "hurts_pct": round(100 * hurts / n, 1)}
        m = sorted(r["margin"] if r["margin"] is not None else 1.0 for r in q)
        res["label_free_tau"] = {f"{int(100 * a)}%": round(m[int(a * n)], 3) for a in (0.1, 0.25, 0.5)}
        # among asked vs not asked at the label-free 25% threshold: how often the answer helps / hurts
        tau = m[int(.25 * n)]
        f = lambda r: hit_at_k(r, 1, .5)
        for grp, sel in (("asked_25pct", lambda r: (r["margin"] if r["margin"] is not None else 1.0) < tau),
                         ("not_asked", lambda r: (r["margin"] if r["margin"] is not None else 1.0) >= tau)):
            idx = [i for i, r in enumerate(q) if sel(r)]
            res[grp] = {"n": len(idx), "helps": sum(1 for i in idx if not f(q[i]) and f(t[i])),
                        "hurts": sum(1 for i in idx if f(q[i]) and not f(t[i]))}
        out[Path(p).stem] = res
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
