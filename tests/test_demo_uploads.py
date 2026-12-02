"""Limited uploads in the read-only demo (VCMR_DEMO_UPLOADS): limits, privacy, routes. No models, no network."""
import importlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vcmr import llm
from vcmr.config import settings

A, B = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"


def video(path, seconds=2, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 64))
    for i in range(int(seconds * fps)):
        w.write(np.full((64, 64, 3), (i * 7) % 255, np.uint8))
    w.release()
    return path


@pytest.fixture
def demo(monkeypatch, tmp_path):
    import vcmr.api.app as mod
    import vcmr.api.upload as up
    for k, v in dict(demo_readonly=True, demo_uploads=True, public_corpus=True, video_dir=tmp_path / "videos",
                     demo_upload_max_videos=2, llm_ledger_path="", s3_bucket="").items():
        monkeypatch.setattr(settings, k, v)
    (tmp_path / "videos").mkdir()
    importlib.reload(mod)
    owned: dict[str, list[str]] = {}
    calls = []

    def listing(user_id, own_only=False):
        own = [{"video_id": v, "owned": True} for v in owned.get(user_id, [])]
        return own if own_only else own + [{"video_id": "v_shared", "owned": False}]
    mod.pipeline = SimpleNamespace(store=SimpleNamespace(list_indexed_videos=listing,
                                                         owns_video=lambda v, u: v in owned.get(u, [])))

    def ingest(video_id, path, user_id):
        calls.append(video_id)
        owned.setdefault(user_id, []).append(video_id)
        up.job_store.set(video_id, "completed", "")
    monkeypatch.setattr(up, "_ingest_local_file", ingest)
    up._pending.clear()
    c = TestClient(mod.app)

    def post(path, user=A, name=None):
        import time
        r = c.post("/upload/local", files={"file": (name or path.name, path.read_bytes())},
                   headers={"Authorization": f"Bearer {user}"} if user else {})
        for _ in range(50):
            if not up._pending:
                break
            time.sleep(0.02)
        return r
    yield SimpleNamespace(c=c, mod=mod, post=post, tmp=tmp_path, owned=owned, calls=calls, dir=tmp_path / "videos")
    monkeypatch.undo()
    importlib.reload(mod)


def test_upload_works_and_is_private(demo):
    r = demo.post(video(demo.tmp / "a.mp4"))
    assert r.status_code == 200 and len(demo.calls) == 1
    ids = lambda u: [v["video_id"] for v in demo.c.get("/corpus/videos", headers={"Authorization": f"Bearer {u}"}).json()["videos"]]
    assert ids(A) == [r.json()["video_id"], "v_shared"] and ids(B) == ["v_shared"]


def test_limits(demo, monkeypatch):
    small = video(demo.tmp / "a.mp4")
    assert demo.post(small, user=None).status_code == 403                      # no browser ID
    assert demo.post(small, name="a.txt").status_code == 400
    (demo.tmp / "b.mp4").write_bytes(b"not a video")
    assert "could not be read" in demo.post(demo.tmp / "b.mp4").json()["detail"]
    monkeypatch.setattr(settings, "demo_upload_max_sec", 1)
    assert demo.post(small).status_code == 400
    monkeypatch.setattr(settings, "demo_upload_max_sec", 300)
    monkeypatch.setattr(settings, "demo_upload_max_mb", 0)
    monkeypatch.setattr(settings, "demo_upload_max_mb", 1e-5)
    assert demo.post(small).status_code == 400
    monkeypatch.setattr(settings, "demo_upload_max_mb", 100)
    assert list(demo.dir.iterdir()) == []                                       # refused files are not kept
    assert [demo.post(small).status_code for _ in range(3)] == [200, 200, 403]  # 2 per browser
    assert demo.post(small, user=B).status_code == 200
    monkeypatch.setattr(settings, "demo_upload_max_total", 3)
    assert demo.post(small, user="33333333-3333-4333-8333-333333333333").status_code == 503


def test_refused_when_the_budget_is_used_up(demo, monkeypatch):
    monkeypatch.setattr(llm.ledger, "total", lambda: 3.0)
    assert demo.post(video(demo.tmp / "a.mp4")).status_code == 503 and not demo.calls


def test_other_routes_stay_closed(demo):
    assert demo.c.post("/upload/initiate", json={}).status_code == 404
    assert demo.c.post("/upload/ingest", json={}).status_code == 404
    assert demo.c.post("/corpus/refresh-bm25").status_code == 403
    assert demo.c.get("/debug/stage-health").status_code == 403
    h = {"Authorization": f"Bearer {A}"}
    assert demo.c.delete("/corpus/videos/v_shared", headers=h).status_code == 404   # not the caller's
    assert demo.c.get("/config").json()["uploads"] == {"max_videos": 2, "max_mb": 100, "max_minutes": 5}


def test_search_picks_up_index_changes(demo, monkeypatch):
    refreshed = []
    n = {"count": 5}
    bm25 = SimpleNamespace(_payloads=[0] * 5, refresh=lambda: refreshed.append(1))
    demo.mod.pipeline = SimpleNamespace(
        store=SimpleNamespace(client=SimpleNamespace(count=lambda *a, **k: SimpleNamespace(**n))), bm25_index=bm25,
        clear_cache=lambda: None,
        search=lambda *a: SimpleNamespace(results=[], clarify=None, used_context=False, stage_ms={}))
    demo.c.post("/query", json={"query": "x"})
    assert not refreshed
    n["count"] = 7
    monkeypatch.setattr(demo.mod, "_index_checked", 0.0)
    demo.c.post("/query", json={"query": "x"})
    assert len(refreshed) == 1
