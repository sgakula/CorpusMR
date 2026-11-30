"""Localization given the video (Loc@t) in the deployed eval: definition, and that it never leaks into R@1."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from vcmr.eval_metrics import compute_metrics, first_in_video, hit_at_k, loc_hit
from vcmr.models import RetrievalCandidate, QueryResult

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_context  # noqa: E402


def _res(preds, loc=None, vid="gt", s=10.0, e=20.0):
    r = {"video_id": vid, "gt_start": s, "gt_end": e,
         "predictions": [{"video_id": v, "start_sec": a, "end_sec": b} for v, a, b in preds]}
    r["loc_pred"] = None if loc is None else {"start_sec": loc[0], "end_sec": loc[1]}
    return r


def test_loc_counts_within_video_choice_but_r1_still_needs_rank1():
    # Wrong video at rank 1, but the moment chosen inside the correct video is right.
    r = _res([("x", 10, 20), ("gt", 10, 20)], loc=(10, 20))
    assert not hit_at_k(r, 1, 0.5)
    assert loc_hit(r, 0.5)
    m = compute_metrics([r])
    assert m["R@1_IoU=0.5"]["value"] == 0.0
    assert m["Loc@0.5"]["value"] == 100.0


def test_loc_thresholds_and_missing_video():
    # IoU of (10,16) with (10,20) is 0.6: a hit at .3 and .5. (10,13) has IoU 0.3: a hit only at .3.
    rs = [_res([], loc=(10, 16)), _res([], loc=(10, 13)), _res([], loc=None)]
    m = compute_metrics(rs)
    assert m["Loc@0.3"]["value"] == round(100 * 2 / 3, 2)
    assert m["Loc@0.5"]["value"] == round(100 / 3, 2)
    assert m["loc_gt_video_in_pool"]["value"] == round(100 * 2 / 3, 2)


def test_loc_absent_when_not_recorded():
    m = compute_metrics([{"video_id": "gt", "gt_start": 0, "gt_end": 1, "predictions": []}])
    assert "Loc@0.5" not in m


def test_first_in_video_handles_dicts_and_objects():
    c = [RetrievalCandidate("a", 0, 1, .9, "text"), RetrievalCandidate("gt", 5, 9, .8, "text"),
         RetrievalCandidate("gt", 1, 2, .7, "text")]
    assert first_in_video(c, "gt") is c[1]
    assert first_in_video([{"video_id": "gt", "start_sec": 3}], "gt")["start_sec"] == 3
    assert first_in_video(c, "zz") is None


class _Grounder:
    def __init__(self):
        self.calls = []

    def ground(self, cand, query=""):
        self.calls.append((cand.video_id, query))
        return QueryResult(video_id=cand.video_id, start_sec=cand.start_sec + 1, end_sec=cand.end_sec - 1, confidence=1.0)


def _pipe_out(cands):
    pipe = SimpleNamespace(grounder=_Grounder())
    return pipe, SimpleNamespace(candidates=cands)


def test_loc_prediction_sources():
    cands = [RetrievalCandidate("a", 0, 10, .9, "text"), RetrievalCandidate("gt", 20, 40, .5, "text")]

    # 1. GT video already in the grounded top-k: reuse that prediction, no extra call.
    pipe, out = _pipe_out(cands)
    preds = [{"video_id": "a", "start_sec": 0, "end_sec": 10}, {"video_id": "gt", "start_sec": 22, "end_sec": 30}]
    loc, src = eval_context.loc_prediction(pipe, out, preds, "gt", "q", ground=True)
    assert (loc, src) == ({"start_sec": 22, "end_sec": 30}, "topk") and not pipe.grounder.calls

    # 2. GT video only further down the candidate pool: ground its first candidate once, with the search text.
    pipe, out = _pipe_out(cands)
    loc, src = eval_context.loc_prediction(pipe, out, preds[:1], "gt", "q text", ground=True)
    assert (loc, src) == ({"start_sec": 21, "end_sec": 39}, "grounded_extra")
    assert pipe.grounder.calls == [("gt", "q text")]

    # 3. Flag off: raw candidate bounds, no call.
    pipe, out = _pipe_out(cands)
    loc, src = eval_context.loc_prediction(pipe, out, preds[:1], "gt", "q", ground=False)
    assert (loc, src) == ({"start_sec": 20, "end_sec": 40}, "raw_candidate") and not pipe.grounder.calls

    # 4. GT video not in the pool at all: a miss.
    pipe, out = _pipe_out(cands[:1])
    assert eval_context.loc_prediction(pipe, out, preds[:1], "gt", "q", ground=True) == (None, "not_in_pool")
