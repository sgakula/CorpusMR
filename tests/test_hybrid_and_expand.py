"""Hybrid ranking (append's videos, timeline's moment) and expanding boundary grounding."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from vcmr.models import QueryResult, RetrievalCandidate
from vcmr.retrieval import grounder as G

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_context  # noqa: E402


class _Grounder:
    def ground(self, c, query=""):
        return QueryResult(video_id=c.video_id, start_sec=c.start_sec, end_sec=c.end_sec, confidence=c.score)


def _c(v, s, sc=0.5):
    return RetrievalCandidate(v, s, s + 5, sc, "text")


def test_hybrid_keeps_append_video_slots_and_timeline_moment_order():
    pipe = SimpleNamespace(grounder=_Grounder(), _executor=SimpleNamespace(map=map))
    append_out = SimpleNamespace(candidates=[_c("A", 0), _c("B", 10), _c("A", 20)], clarify=None)
    timeline_out = SimpleNamespace(candidates=[_c("B", 30), _c("A", 40), _c("C", 0)], clarify=None)
    q = {"query": "q", "video_id": "A", "gt_start": 40, "gt_end": 45}
    r = eval_context.derive_hybrid(pipe, q, append_out, timeline_out, top_k=3, loc_ground=False)
    got = [(p["video_id"], p["start_sec"]) for p in r["predictions"]]
    # Video order A, B, A as in append; inside A the timeline's event (40) comes before append's own (0, 20).
    assert got == [("A", 40), ("B", 30), ("A", 0)]
    assert r["loc_pred"] == {"start_sec": 40, "end_sec": 45}


def test_expand_grounding_may_cover_adjacent_events_but_must_overlap(monkeypatch):
    g = G.TemporalGrounder()
    monkeypatch.setattr(G.settings, "gemini_api_key", "x")
    monkeypatch.setattr(g, "_get_client", lambda: None)
    evs = [{"start_sec": s, "end_sec": s + 10, "caption": f"e{s}"} for s in (0, 10, 20, 30, 40)]
    cand = RetrievalCandidate("v", 20, 30, 0.9, "text", caption="e20")

    monkeypatch.setattr(G.llm, "generate", lambda *a, **k: '{"start": 12, "end": 38}')
    r = g.ground(cand, query="q", neighbours=evs)
    assert (r.start_sec, r.end_sec) == (12, 38)

    monkeypatch.setattr(G.llm, "generate", lambda *a, **k: '{"start": -50, "end": 999}')
    r = g.ground(cand, query="q", neighbours=evs)
    assert (r.start_sec, r.end_sec) == (0, 50)  # clipped to the shown window (2 events each side)

    monkeypatch.setattr(G.llm, "generate", lambda *a, **k: '{"start": 0, "end": 8}')
    r = g.ground(cand, query="q", neighbours=evs)
    assert (r.start_sec, r.end_sec) == (20, 30)  # no overlap with the candidate: keep its own bounds
