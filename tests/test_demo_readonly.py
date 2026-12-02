"""Read-only public demo (VCMR_DEMO_READONLY) and the Gemini cap: no models, no network."""
import importlib
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vcmr import llm
from vcmr.config import settings
from vcmr.models import RetrievalCandidate


class _Pipeline:
    def __init__(self):
        self.calls = 0

    def search(self, *args):
        self.calls += 1
        return SimpleNamespace(results=[], clarify=None, used_context=False, stage_ms={})

    class bm25_index:
        _payloads = []
        refresh = staticmethod(lambda: None)

    @staticmethod
    def clear_cache():
        pass


@pytest.fixture
def make_client(monkeypatch):
    import vcmr.api.app as mod

    def make(readonly):
        monkeypatch.setattr(settings, "demo_readonly", readonly)
        importlib.reload(mod)  # the upload router is mounted at import time
        mod.pipeline = _Pipeline()
        return TestClient(mod.app), mod  # no lifespan: models are not loaded
    yield make
    monkeypatch.undo()
    importlib.reload(mod)


def test_off_by_default(make_client):
    assert type(settings).model_fields["demo_readonly"].default is False
    c, _ = make_client(False)
    assert c.get("/config").json() == {"readonly": False, "max_query_chars": None, "search_seconds": None, "uploads": None, "gpu": None}
    assert c.get("/upload/mode").status_code == 200
    assert c.get("/debug/stage-health").status_code == 200
    assert c.post("/corpus/refresh-bm25").status_code == 200
    assert c.post("/query", json={"query": "x" * 1000}).status_code == 200


def test_readonly_blocks_changes(make_client):
    c, mod = make_client(True)
    assert c.get("/config").json() == {"readonly": True, "max_query_chars": 300, "search_seconds": None, "uploads": None, "gpu": None}
    assert not [r.path for r in mod.app.routes if getattr(r, "path", "").startswith("/upload")]
    assert c.get("/upload/mode").status_code == 404
    assert c.post("/upload/local", files={"file": ("a.mp4", b"x")}).status_code == 404
    assert c.delete("/corpus/videos/v_x").status_code == 403
    assert c.post("/corpus/refresh-bm25").status_code == 403
    assert c.get("/debug/stage-health").status_code == 403
    assert c.get("/debug/stage-health?reset=true").status_code == 403
    assert c.get("/health").status_code == 200


def test_readonly_limits_query_length(make_client):
    c, mod = make_client(True)
    assert c.post("/query", json={"query": "x" * 300}).status_code == 200
    assert c.post("/query", json={"query": "x" * 301}).status_code == 422
    assert c.post("/query", json={"query": "x", "context": "y" * 301}).status_code == 422
    assert mod.pipeline.calls == 1  # rejected queries never reach the search


def test_progress_reports_stages_of_its_own_search(make_client):
    from vcmr import progress
    c, mod = make_client(True)
    base = mod.pipeline.search
    mod.pipeline.search = lambda *a: (progress.stage("retrieve"), progress.stage("rerank"), base(*a))[-1]
    assert c.post("/query", json={"query": "x", "progress_id": "search-1"}).status_code == 200
    assert c.get("/query/progress/search-1").json() == {"stages": ["retrieve", "rerank"]}
    assert c.get("/query/progress/unknown-id").json() == {"stages": []}
    assert c.post("/query", json={"query": "x"}).status_code == 200  # no ID: nothing recorded
    assert len(mod._progress) == 1
    assert c.post("/query", json={"query": "x", "progress_id": "bad id!"}).status_code == 422


def test_readonly_video_list_is_read_once(make_client):
    c, mod = make_client(True)
    reads = []
    mod.pipeline.store = SimpleNamespace(list_indexed_videos=lambda user_id, own_only=False: reads.append(user_id) or [{"video_id": "v"}])
    for visitor in ("11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"):
        r = c.get("/corpus/videos", headers={"Authorization": f"Bearer {visitor}"})
        assert r.json() == {"videos": [{"video_id": "v"}]}
    assert len(reads) == 1


def test_stages_fall_back_at_the_cap(monkeypatch, tmp_path):
    from vcmr.retrieval.grounder import TemporalGrounder
    from vcmr.retrieval.intent import IntentClassifier
    from vcmr.retrieval.rewriter import QueryRewriter

    ledger = tmp_path / "spend.jsonl"
    ledger.write_text(json.dumps({"usd": 0.03}) + "\n")
    monkeypatch.setattr(settings, "gemini_api_key", "unused")
    monkeypatch.setattr(settings, "llm_ledger_path", str(ledger))
    monkeypatch.setattr(settings, "llm_budget_usd", 0.03)
    monkeypatch.setattr(llm, "ledger", llm._Ledger())
    no_call = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **k: pytest.fail("Gemini was called above the cap")))
    with pytest.raises(llm.BudgetExceeded):
        llm.ledger.check("test")
    for stage in (IntentClassifier(), QueryRewriter(), TemporalGrounder()):
        monkeypatch.setattr(type(stage), "_get_client", lambda self: no_call)
    assert IntentClassifier().classify("a cap test query") == "hybrid"
    assert QueryRewriter().rewrite_hyde("a cap test query") == "a cap test query"
    cand = RetrievalCandidate(video_id="v", event_id="e", start_sec=10, end_sec=30, score=0.9, source="text", caption="c")
    neighbours = [{"start_sec": 0, "end_sec": 10, "caption": "a"}, {"start_sec": 10, "end_sec": 30, "caption": "c"}]
    out = TemporalGrounder().ground(cand, query="q", neighbours=neighbours)
    assert (out.video_id, out.start_sec, out.end_sec) == ("v", 10, 30)
