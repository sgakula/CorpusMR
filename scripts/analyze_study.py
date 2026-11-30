"""Analyse the user study log (results/study/log.jsonl, written by /study/log; see study/PROTOCOL.md).

Per participant and condition (practice tasks excluded):
  found     selected a result from the target video that overlaps the target moment (IoU > 0)
  accurate  selected a result from the target video with IoU >= 0.3
  time      seconds to a correct selection; failures (wrong pick, give up, timeout) count as the 180 s cap
  queries   descriptions typed; followups: answers to the before/after question; seq: single ease question 1-7
  tlx       mean of the five raw NASA-TLX items (0-100, lower is better)
Follow-up minus baseline is averaged over participants, with a 95% bootstrap CI over participants and an exact
two-sided sign-flip permutation test (paired, small n).
Usage:  python scripts/analyze_study.py [--log results/study/log.jsonl] [--out results/study/summary.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAP = 180.0


def iou(a0, a1, b0, b1):
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def paired(diffs, n_boot=10000, seed=0):
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    if n <= 16:  # exact sign-flip test
        flips = [abs(sum(s * d for s, d in zip(signs, diffs))) / n for signs in itertools.product((1, -1), repeat=n)]
    else:
        flips = [abs(sum(rng.choice((1, -1)) * d for d in diffs)) / n for _ in range(n_boot)]
    p = sum(f >= abs(mean) - 1e-12 for f in flips) / len(flips)
    return {"mean": round(mean, 3), "ci95": [round(lo, 3), round(hi, 3)], "p": round(p, 4), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "results/study/log.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/study/summary.json"))
    args = ap.parse_args()
    events = [json.loads(l) for l in Path(args.log).read_text().splitlines() if l.strip()]
    tasks = defaultdict(list)            # (pid, cond) -> task rows
    seq, tlx, final = {}, defaultdict(dict), {}
    for e in events:
        pid = e["pid"]
        if e["type"] == "task_end" and not e.get("practice"):
            g, pk = e["gt"], e.get("pick")
            ok = bool(pk) and pk["video_id"] == g["video_id"]
            ov = iou(pk["start"], pk["end"], g["start"], g["end"]) if ok else 0.0
            tasks[(pid, e["cond"])].append({"task": e["task"], "found": ok and ov > 0, "accurate": ok and ov >= 0.3,
                                            "time": e["t"] if ok and ov > 0 else CAP, "outcome": e["outcome"],
                                            "queries": e["n_queries"], "followups": e["n_followups"]})
        elif e["type"] == "seq" and not e.get("practice"):
            seq[(pid, e["task"])] = e["value"]
        elif e["type"] == "tlx":
            tlx[pid][e["cond"]] = sum(e["values"].values()) / len(e["values"])
        elif e["type"] == "final":
            final[pid] = e
    pids = sorted({p for p, _ in tasks})
    per = {}
    for pid in pids:
        per[pid] = {}
        for cond in ("baseline", "followup"):
            rows = tasks.get((pid, cond), [])
            if not rows:
                continue
            m = lambda k: sum(float(r[k]) for r in rows) / len(rows)
            per[pid][cond] = {"n_tasks": len(rows), "found": m("found"), "accurate": m("accurate"), "time": m("time"),
                              "queries": m("queries"), "followups": m("followups"),
                              "seq": (sum(seq.get((pid, r["task"]), 0) for r in rows) / len(rows)) if rows else None,
                              "tlx": tlx[pid].get(cond)}
    complete = [p for p in pids if {"baseline", "followup"} <= set(per[p])]
    summary = {"participants": len(pids), "complete": len(complete), "per_participant": per, "conditions": {}, "followup_minus_baseline": {}}
    for k in ("found", "accurate", "time", "queries", "followups", "seq", "tlx"):
        for cond in ("baseline", "followup"):
            vals = [per[p][cond][k] for p in complete if per[p][cond][k] is not None]
            summary["conditions"].setdefault(cond, {})[k] = round(sum(vals) / len(vals), 3) if vals else None
        diffs = [per[p]["followup"][k] - per[p]["baseline"][k] for p in complete
                 if per[p]["followup"][k] is not None and per[p]["baseline"][k] is not None]
        if diffs:
            summary["followup_minus_baseline"][k] = paired(diffs)
    used = [r for p in complete for r in tasks[(p, "followup")]]
    summary["followup_tasks_with_an_answer"] = round(sum(r["followups"] > 0 for r in used) / len(used), 3) if used else None
    summary["preference"] = {v: sum(f.get("preference") == v for f in final.values()) for v in ("baseline", "followup", "none", "")}
    summary["recall_context"] = {v: sum(f.get("recall_context") == v for f in final.values()) for v in ("Usually", "Sometimes", "Rarely", "")}
    summary["comments"] = {p: f.get("comment", "") for p, f in final.items() if f.get("comment")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("participants", "complete", "conditions", "followup_minus_baseline",
                                              "followup_tasks_with_an_answer", "preference")}, indent=1))


if __name__ == "__main__":
    main()
