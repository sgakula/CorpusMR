"""Charades-STA test annotations in the val_1-style JSON that eval_context.py reads, with simulated answers.

Charades-STA sentences were written one per moment (no paragraphs), so the answer to "what happened just before /
after?" is another annotated moment of the same video that does not overlap the query moment: the nearest one that
ends before the query starts ("before"), else the nearest one that starts after it ends ("after"); 1 s of overlap is
tolerated. Paraphrases of the same moment are skipped because they overlap it. Queries with no such moment get no
answer and are not evaluated. Also writes a 20/80 dev/test video split.
Usage:  python scripts/make_charades_ann.py
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/benchmarks/charades_sta"
TOL = 1.0


def main():
    rows = defaultdict(list)
    for line in (D / "charades_sta_test.txt").read_text().splitlines():
        if not line.strip():
            continue
        head, sent = line.split("##", 1)
        vid, s, e = head.split()
        rows[vid].append((float(s), float(e), sent.strip()))
    out, n_q, n_ctx, rels = {}, 0, 0, defaultdict(int)
    for vid, anns in sorted(rows.items()):
        cap = cv2.VideoCapture(str(D / "videos" / f"{vid}.mp4"))
        fps, nf = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        dur = round(nf / fps, 2) if fps else None
        ctxs = []
        for s, e, _ in anns:
            before = [(s - oe, t) for os_, oe, t in anns if oe <= s + TOL and os_ < s - TOL]
            after = [(os_ - e, t) for os_, oe, t in anns if os_ >= e - TOL and oe > e + TOL]
            if before:
                ctxs.append([min(before)[1], "before"])
            elif after:
                ctxs.append([min(after)[1], "after"])
            else:
                ctxs.append(None)
            n_q += 1
            if ctxs[-1]:
                n_ctx += 1
                rels[ctxs[-1][1]] += 1
        out[vid] = {"duration": dur, "timestamps": [[s, e] for s, e, _ in anns],
                    "sentences": [t for _, _, t in anns], "contexts": ctxs}
    (D / "charades_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    vids = sorted(out)
    random.Random(0).shuffle(vids)
    k = len(vids) // 5
    split = {"dev": sorted(vids[:k]), "test": sorted(vids[k:]), "note": "Charades-STA test videos, 20/80 by video, seed 0"}
    (ROOT / "results/naacl/charades_split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    print(f"{len(out)} videos, {n_q} queries, {n_ctx} with an answer ({dict(rels)}); dev {k} / test {len(vids) - k} videos")


if __name__ == "__main__":
    main()
