"""Pick the target moments for the user study (study/PROTOCOL.md) and write study/tasks.json.

Targets are ActivityNet Captions val_1 moments of the 76 *test* videos (results/naacl/context_split.json), one per
video, drawn at random (seed 0) among moments of 8-60 s that start at least 15 s into the video, so there is
something before them to remember. One extra moment from a *dev* video is the practice task. The annotated sentence is
never shown to participants: they watch the clip and describe it in their own words.
Usage:  python scripts/make_study_tasks.py [--n 8]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "data/benchmarks/anetcaps/val_1.json"
SPLIT = ROOT / "results/naacl/context_split.json"
OUT = ROOT / "study/tasks.json"
PAD = 15.0  # seconds of video shown before and after the target moment


def pick(ann, vids, rng):
    out = []
    for vid in vids:
        info = ann[vid]
        ok = [(s, e) for s, e in info["timestamps"] if 8 <= e - s <= 60 and s >= PAD]
        if ok:
            s, e = rng.choice(ok)
            dur = info.get("duration") or e + PAD
            out.append({"video_id": vid, "gt_start": round(s, 2), "gt_end": round(e, 2),
                        "clip_start": round(max(0.0, s - PAD), 2), "clip_end": round(min(dur, e + PAD), 2)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="tasks per participant (half per condition)")
    args = ap.parse_args()
    ann, split = json.loads(ANN.read_text()), json.loads(SPLIT.read_text())
    rng = random.Random(0)
    test = sorted(split["test"])
    rng.shuffle(test)
    tasks = pick(ann, test, rng)[: args.n]
    practice = pick(ann, sorted(split["dev"]), rng)[:1]
    assert len(tasks) == args.n and practice, "not enough eligible moments"
    for i, t in enumerate(tasks, 1):
        t["task_id"] = f"T{i}"
    practice[0]["task_id"] = "P0"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"practice": practice[0], "tasks": tasks, "pad_sec": PAD,
                               "note": "make_study_tasks.py, seed 0; targets from test videos"}, indent=1))
    print(f"wrote {OUT}: practice + {len(tasks)} tasks")


if __name__ == "__main__":
    main()
