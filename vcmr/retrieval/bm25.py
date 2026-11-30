from __future__ import annotations

import re
import threading

from loguru import logger

from vcmr.config import settings
from vcmr.indexing.qdrant_store import QdrantStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class BM25Index:
    """In-memory BM25 keyword index over event text documents."""

    def __init__(self, store: QdrantStore):
        self._store = store
        self._bm25 = None
        self._payloads: list[dict] = []
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self._bm25 is not None

    def build(self) -> None:
        from rank_bm25 import BM25Okapi

        payloads = self._store.scroll_all_events()
        if not payloads:
            logger.warning("BM25: no events found in Qdrant, index is empty")
            return

        corpus = [self._tokenize(p.get("text_document", "")) for p in payloads]
        bm25 = BM25Okapi(corpus)

        with self._lock:
            self._bm25 = bm25
            self._payloads = payloads

        logger.info(f"BM25 index built with {len(payloads)} documents")

    def refresh(self) -> None:
        self.build()

    def search(self, query: str, top_k: int = settings.top_k_text, user_id: str | None = None) -> list[dict]:
        with self._lock:
            bm25 = self._bm25
            payloads = self._payloads

        if bm25 is None or not payloads:
            return []

        tokenized_query = self._tokenize(query)
        scores = bm25.get_scores(tokenized_query)

        max_score = max(scores) if len(scores) > 0 else 1.0
        if max_score <= 0:
            return []

        scored = [(i, s / max_score) for i, s in enumerate(scores) if s > 0]
        scored.sort(key=lambda x: -x[1])

        results = []
        for i, norm_score in scored:
            p = payloads[i]
            owner = p.get("user_id") or ""
            if user_id and owner != user_id and not (settings.public_corpus and owner == ""):
                continue
            results.append({
                "score": norm_score,
                "event_id": p["event_id"],
                "video_id": p["video_id"],
                "start_sec": p["start_sec"],
                "end_sec": p["end_sec"],
                "caption": p.get("caption", ""),
                "transcript": p.get("transcript", ""),
            })
            if len(results) >= top_k:
                break
        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())
