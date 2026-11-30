"""Unit tests for context retrieval, timeline re-scoring, and clarification prompts (no network/GPU)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from vcmr.config import settings
from vcmr.models import RetrievalCandidate
from vcmr.retrieval.pipeline import RetrievalPipeline, _infer_relation


class _StubEmbedder:
    def embed_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


class _StubVisual:
    def encode_text_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


class _StubIntent:
    def classify(self, q: str) -> str:
        return "hybrid"


class _StubDecomposer:
    def decompose(self, q: str) -> list[str]:
        return [q]


class _StubRewriter:
    def __init__(self, rewritten: str):
        self.rewritten = rewritten
        self.calls = 0

    def rewrite_hyde(self, q: str, intent: str = "hybrid") -> str:
        self.calls += 1
        return self.rewritten


class _StubGrounder:
    def ground(self, c: RetrievalCandidate, query: str = ""):
        from vcmr.models import QueryResult
        return QueryResult(
            video_id=c.video_id,
            start_sec=c.start_sec,
            end_sec=c.end_sec,
            confidence=c.score,
            caption=c.caption,
        )


class _StubBM25:
    def __init__(self, hits_by_query: dict[str, list[dict]] | None = None):
        self.hits_by_query = hits_by_query or {}
        self.is_ready = bool(hits_by_query)

    def search(self, query: str, top_k: int = 40, user_id: str | None = None) -> list[dict]:
        for k, v in self.hits_by_query.items():
            if k in query:
                return v[:top_k]
        return []


class _StubReranker:
    def __init__(self, score_fn):
        self.score_fn = score_fn

    def score(self, query: str, candidates: list[RetrievalCandidate]) -> list[float]:
        return [float(self.score_fn(query, c)) for c in candidates]

    def rerank(self, query: str, candidates: list[RetrievalCandidate], top_k: int = 12) -> list[RetrievalCandidate]:
        out = []
        for c in candidates:
            sc = float(self.score_fn(query, c))
            out.append(RetrievalCandidate(
                video_id=c.video_id, start_sec=c.start_sec, end_sec=c.end_sec,
                score=sc, source=c.source, event_id=c.event_id,
                caption=c.caption, transcript=c.transcript,
            ))
        out.sort(key=lambda x: x.score, reverse=True)
        return out[:top_k]


class _StubStore:
    def __init__(self, events_by_vid: dict[str, list[dict]]):
        self.events_by_vid = events_by_vid

    def search_events(self, vec, top_k=40, video_id=None, user_id=None):
        if video_id is not None:
            return self.events_by_vid.get(video_id, [])[:top_k]
        all_evs = [e for evs in self.events_by_vid.values() for e in evs]
        return sorted(all_evs, key=lambda e: e["score"], reverse=True)[:top_k]

    def search_subclips(self, vec, top_k=40, video_id=None, user_id=None):
        return []

    def get_video_events(self, video_id: str) -> list[dict]:
        return sorted(self.events_by_vid.get(video_id, []), key=lambda e: e["start_sec"])


def _make_pipe(events_by_vid, score_fn, *, bm25_hits=None, rewritten="hyde synthetic caption") -> RetrievalPipeline:
    p = RetrievalPipeline.__new__(RetrievalPipeline)
    p.text_embedder = _StubEmbedder()
    p.visual_encoder = _StubVisual()
    p.store = _StubStore(events_by_vid)
    p.text_reranker = _StubReranker(score_fn)
    p.video_reranker = None
    p.grounder = _StubGrounder()
    p.intent_classifier = _StubIntent()
    p.rewriter = _StubRewriter(rewritten)
    p.decomposer = _StubDecomposer()
    p.bm25_index = _StubBM25(bm25_hits)
    p.video_selector = None
    p._executor = ThreadPoolExecutor(max_workers=2)
    p._query_cache = {}
    p._cache_max_size = 32
    return p


def test_context_mode_triggers_hyde_when_scores_are_weak(monkeypatch):
    monkeypatch.setattr(settings, "ground_expand", False)  # the stub grounder only tightens
    old_clip = settings.clip_enabled
    old_gate = settings.gate_enabled
    old_null = settings.null_threshold
    try:
        settings.clip_enabled = False
        settings.gate_enabled = True
        settings.null_threshold = 0.0
        events = {
            "v_bad": [{"event_id": "b1", "video_id": "v_bad", "start_sec": 0.0, "end_sec": 10.0, "score": 0.60, "caption": "noise"}],
            "v_good": [
                {"event_id": "g0", "video_id": "v_good", "start_sec": 0.0, "end_sec": 10.0, "score": 0.90, "caption": "he puts on a helmet"},
                {"event_id": "g1", "video_id": "v_good", "start_sec": 10.0, "end_sec": 20.0, "score": 0.65, "caption": "cyclist rides downhill"},
            ],
        }

        def score_fn(q, c):
            if "hyde" in q and c.video_id == "v_good" and c.event_id == "g1":
                return 0.85
            return 0.02

        pipe = _make_pipe(
            events,
            score_fn,
            bm25_hits={"hyde": [{"event_id": "g1", "video_id": "v_good", "start_sec": 10.0, "end_sec": 20.0, "score": 1.0, "caption": "cyclist rides downhill"}]},
            rewritten="hyde cyclist rides downhill",
        )
        out = pipe.search("he rides", context="he puts on a helmet", relation="before", top_k=5)
        assert pipe.rewriter.calls == 1
        assert "hyde_rewrite" in out.stage_ms
        assert out.results[0].video_id == "v_good"
        assert out.results[0].start_sec == 10.0
        # The ranked pool behind the results is exposed for evaluation (Loc given the video).
        assert out.candidates and out.candidates[0].video_id == out.results[0].video_id
        assert [c.score for c in out.candidates] == sorted((c.score for c in out.candidates), reverse=True)
    finally:
        settings.clip_enabled = old_clip
        settings.gate_enabled = old_gate
        settings.null_threshold = old_null


def test_proximity_decay_prefers_adjacent_before_over_distant_prefix(monkeypatch):
    # Written for decay on (45 s); the default is now off (task 1), so pin it to keep testing the mechanism.
    monkeypatch.setattr(settings, "context_decay_sec", 45.0)
    events = {
        "v_dive": [
            {"event_id": "d0", "video_id": "v_dive", "start_sec": 0.0, "end_sec": 10.0, "score": 0.88, "caption": "diver in blue trunks stands"},
            {"event_id": "d1", "video_id": "v_dive", "start_sec": 10.0, "end_sec": 22.0, "score": 0.50, "caption": "diver in red trunks flips"},
            {"event_id": "d2", "video_id": "v_dive", "start_sec": 80.0, "end_sec": 95.0, "score": 0.50, "caption": "another diver jumps"},
        ]
    }
    # d2 has slightly higher query score, so unbounded prefix max would falsely rank d2 ahead of d1.
    def score_fn(q, c):
        return 0.52 if c.event_id == "d2" else 0.45

    pipe = _make_pipe(events, score_fn)
    c1 = RetrievalCandidate("v_dive", 10.0, 22.0, 0.50, "text", event_id="d1", caption="diver in red trunks flips")
    c2 = RetrievalCandidate("v_dive", 80.0, 95.0, 0.55, "text", event_id="d2", caption="another diver jumps")
    ranked = pipe._apply_context("diver flips", "diver in blue trunks", "before", [c2, c1], None, {})
    assert ranked[0].event_id == "d1"


def test_representative_per_video_prevents_single_video_monopoly():
    events = {
        "v1": [
            {"event_id": "e1a", "video_id": "v1", "start_sec": 0.0, "end_sec": 10.0, "score": 0.90, "caption": "ctx"},
            {"event_id": "e1b", "video_id": "v1", "start_sec": 10.0, "end_sec": 20.0, "score": 0.60, "caption": "target"},
            {"event_id": "e1c", "video_id": "v1", "start_sec": 50.0, "end_sec": 60.0, "score": 0.45, "caption": "unrelated junk"},
        ],
        "v2": [
            {"event_id": "e2a", "video_id": "v2", "start_sec": 0.0, "end_sec": 10.0, "score": 0.80, "caption": "ctx2"},
            {"event_id": "e2b", "video_id": "v2", "start_sec": 10.0, "end_sec": 20.0, "score": 0.60, "caption": "runner up"},
        ],
    }

    def score_fn(q, c):
        return {"e1b": 0.80, "e1c": 0.05, "e2b": 0.70}[c.event_id]

    pipe = _make_pipe(events, score_fn)
    cands = [
        RetrievalCandidate("v1", 10.0, 20.0, 0.85, "text", event_id="e1b"),
        RetrievalCandidate("v1", 50.0, 60.0, 0.05, "text", event_id="e1c"),
        RetrievalCandidate("v2", 10.0, 20.0, 0.72, "text", event_id="e2b"),
    ]
    ranked = pipe._apply_context("target", "ctx", "before", cands, None, {})
    assert [c.event_id for c in ranked] == ["e1b", "e2b", "e1c"]


def test_tiny_scores_do_not_inflate_and_edge_event_is_preserved(monkeypatch):
    # Written for decay on (45 s); the default is now off (task 1), so pin it to keep testing the mechanism.
    monkeypatch.setattr(settings, "context_decay_sec", 45.0)
    events = {
        "v_edge": [
            {"event_id": "ev0", "video_id": "v_edge", "start_sec": 0.0, "end_sec": 15.0, "score": 0.55, "caption": "first clip"},
            {"event_id": "ev1", "video_id": "v_edge", "start_sec": 60.0, "end_sec": 75.0, "score": 0.50, "caption": "late noise"},
        ]
    }

    def score_fn(q, c):
        return 0.03

    pipe = _make_pipe(events, score_fn)
    # Weak 0.03 scores must remain low (< 0.25), never inflated to ~1.0.
    weak = pipe._apply_context("q", "ctx", "before", [
        RetrievalCandidate("v_edge", 60.0, 75.0, 0.03, "text", event_id="ev1"),
    ], None, {})
    assert weak[0].score < 0.25

    # Strong start=0 clip (0.93) with no prior segment must beat late weak segment (0.30).
    def strong_start_fn(q, c):
        return 0.90 if c.event_id == "ev0" else 0.20

    pipe2 = _make_pipe(events, strong_start_fn)
    out = pipe2._apply_context("q", "ctx", "before", [
        RetrievalCandidate("v_edge", 0.0, 15.0, 0.93, "text", event_id="ev0"),
        RetrievalCandidate("v_edge", 60.0, 75.0, 0.30, "text", event_id="ev1"),
    ], None, {})
    assert out[0].event_id == "ev0"


def test_infer_relation_and_clarify_hints():
    assert _infer_relation("right after she opened the door", None) == "after"
    assert _infer_relation("right after she opened the door", "before") == "before"  # explicit wins
    assert _infer_relation("he picked up the bag", None) == "before"

    events = {
        "v1": [
            {"event_id": "1a", "video_id": "v1", "start_sec": 0.0, "end_sec": 8.0, "score": 0.7, "caption": "puts on red helmet"},
            {"event_id": "1b", "video_id": "v1", "start_sec": 8.0, "end_sec": 18.0, "score": 0.8, "caption": "rides bike"},
        ],
        "v2": [
            {"event_id": "2a", "video_id": "v2", "start_sec": 0.0, "end_sec": 8.0, "score": 0.7, "caption": "opens garage door"},
            {"event_id": "2b", "video_id": "v2", "start_sec": 8.0, "end_sec": 18.0, "score": 0.78, "caption": "rides bike"},
        ],
    }
    pipe = _make_pipe(events, lambda q, c: 0.8)
    old_thresh = settings.ask_margin_threshold
    try:
        settings.ask_margin_threshold = 0.1
        clarify = pipe._clarify_prompt([
            RetrievalCandidate("v1", 8.0, 18.0, 0.80, "text", event_id="1b"),
            RetrievalCandidate("v2", 8.0, 18.0, 0.78, "text", event_id="2b"),
        ])
        assert clarify is not None
        assert len(clarify["hints"]) == 2
        assert clarify["hints"][0]["before"] == "puts on red helmet"
        assert clarify["hints"][1]["before"] == "opens garage door"
    finally:
        settings.ask_margin_threshold = old_thresh
