"""Hosted demo: the operator's corpus is shared, each visitor's uploads stay private (VCMR_PUBLIC_CORPUS)."""
import numpy as np
import pytest

from vcmr.config import settings
from vcmr.indexing.qdrant_store import QdrantStore
from vcmr.models import Event


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "text_embed_dim", 4)
    s = QdrantStore(url="", api_key="", path=str(tmp_path / "q"))
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for vid, owner in (("shared_vid", None), ("alice_vid", "alice"), ("bob_vid", "bob")):
        ev = Event(video_id=vid, event_id=f"{vid}_e0", start_sec=0, end_sec=5, caption=f"caption {vid}")
        s.upsert_events([ev], {ev.event_id: vec}, user_id=owner)
    return s, vec


def visible(s, vec, user):
    return {h["video_id"] for h in s.search_events(vec, 10, None, user)}


def listed(s, user):
    return {v["video_id"] for v in s.list_indexed_videos(user_id=user)}


def test_public_corpus_shares_only_operator_videos(store, monkeypatch):
    s, vec = store
    monkeypatch.setattr(settings, "public_corpus", True)
    assert visible(s, vec, "alice") == {"shared_vid", "alice_vid"}
    assert visible(s, vec, "bob") == {"shared_vid", "bob_vid"}
    assert listed(s, "alice") == {"shared_vid", "alice_vid"}
    assert listed(s, "carol") == {"shared_vid"}


def test_private_mode_sees_only_own(store, monkeypatch):
    s, vec = store
    monkeypatch.setattr(settings, "public_corpus", False)
    assert visible(s, vec, "alice") == {"alice_vid"}


def test_visitor_cannot_delete_shared_or_others(store, monkeypatch):
    s, vec = store
    monkeypatch.setattr(settings, "public_corpus", True)
    s.delete_video("shared_vid", user_id="alice")
    s.delete_video("bob_vid", user_id="alice")
    assert visible(s, vec, "bob") == {"shared_vid", "bob_vid"}
    s.delete_video("alice_vid", user_id="alice")
    assert visible(s, vec, "alice") == {"shared_vid"}


def test_ownership_check(store, monkeypatch):
    s, _ = store
    monkeypatch.setattr(settings, "public_corpus", True)
    assert s.owns_video("alice_vid", "alice")
    assert not s.owns_video("alice_vid", "bob")
    assert not s.owns_video("shared_vid", "alice")
    assert not s.owns_video("shared_vid", "")  # the shared corpus has no owner to act as
