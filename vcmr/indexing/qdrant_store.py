from __future__ import annotations

import hashlib
import uuid

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from vcmr.config import settings
from vcmr.models import Event, SubClip

BATCH_SIZE = 100
_EMBEDDED_CLIENTS: dict[str, QdrantClient] = {}


def _deterministic_id(key: str) -> str:
    """Stable UUID from a string key — consistent across Python restarts."""
    return str(uuid.UUID(hashlib.md5(key.encode()).hexdigest()))


class QdrantStore:
    """Manages both Qdrant collections: text events (Path A) and visual sub-clips (Path B)."""

    def __init__(
        self,
        url: str = settings.qdrant_url,
        api_key: str = settings.qdrant_api_key,
        path: str = settings.qdrant_path,
    ):
        if path:
            # Embedded local mode: no server needed, one process at a time. Embedded Qdrant locks its
            # folder, so every store in this process (API + background ingestion) shares one client.
            if path not in _EMBEDDED_CLIENTS:
                _EMBEDDED_CLIENTS[path] = QdrantClient(path=path)
                logger.info(f"Qdrant embedded store at {path}")
            self.client = _EMBEDDED_CLIENTS[path]
            return
        kwargs = {"url": url, "timeout": 60}
        if api_key:
            kwargs["api_key"] = api_key
        self.client = QdrantClient(**kwargs)

    # ── Collection management ────────────────────────────────

    def ensure_collections(self) -> None:
        for name, dim in [
            (settings.text_collection, settings.text_embed_dim),
            (settings.visual_collection, settings.visual_embed_dim),
        ]:
            if not self.client.collection_exists(name):
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )
                logger.info(f"Created collection: {name} (dim={dim})")

        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        for collection in [settings.text_collection, settings.visual_collection]:
            for field in ("video_id", "user_id"):
                try:
                    self.client.create_payload_index(
                        collection_name=collection,
                        field_name=field,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    pass  # index already exists

        try:
            self.client.create_payload_index(
                collection_name=settings.visual_collection,
                field_name="event_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass

    def collection_info(self) -> dict:
        info = {}
        for name in [settings.text_collection, settings.visual_collection]:
            try:
                col = self.client.get_collection(name)
                info[name] = {
                    "points_count": col.points_count,
                    "vectors_count": getattr(col, "vectors_count", None),
                    "status": col.status.value,
                }
            except Exception:
                info[name] = {"points_count": 0, "status": "not_found"}
        return info

    # ── Upsert events (Path A) ───────────────────────────────

    def upsert_events(
        self, events: list[Event], embeddings: dict[str, np.ndarray],
        user_id: str | None = None,
    ) -> None:
        self.ensure_collections()
        points = []
        for event in events:
            emb = embeddings.get(event.event_id)
            if emb is None:
                continue
            points.append(PointStruct(
                id=_deterministic_id(event.event_id),
                vector=emb.tolist(),
                payload={
                    "event_id": event.event_id,
                    "video_id": event.video_id,
                    "user_id": user_id or "",
                    "start_sec": event.start_sec,
                    "end_sec": event.end_sec,
                    "duration": event.duration,
                    "caption": event.caption,
                    "transcript": event.transcript,
                    "text_document": event.text_document,
                    "subclip_ids": event.subclip_ids,
                },
            ))

        self._batch_upsert(settings.text_collection, points)
        logger.info(f"Upserted {len(points)} events to {settings.text_collection}")

    # ── Upsert sub-clips (Path B) ────────────────────────────

    def upsert_subclips(
        self, subclips: list[SubClip], embeddings: dict[str, np.ndarray],
        user_id: str | None = None,
    ) -> None:
        self.ensure_collections()
        points = []
        for sc in subclips:
            emb = embeddings.get(sc.subclip_id)
            if emb is None:
                continue
            points.append(PointStruct(
                id=_deterministic_id(sc.subclip_id),
                vector=emb.tolist(),
                payload={
                    "subclip_id": sc.subclip_id,
                    "event_id": sc.event_id,
                    "video_id": sc.video_id,
                    "user_id": user_id or "",
                    "start_sec": sc.start_sec,
                    "end_sec": sc.end_sec,
                },
            ))

        self._batch_upsert(settings.visual_collection, points)
        logger.info(f"Upserted {len(points)} sub-clips to {settings.visual_collection}")

    def _batch_upsert(self, collection: str, points: list[PointStruct]) -> None:
        for i in range(0, len(points), BATCH_SIZE):
            batch = points[i : i + BATCH_SIZE]
            self.client.upsert(collection_name=collection, points=batch)

    # ── Search ───────────────────────────────────────────────

    @staticmethod
    def _user_condition(user_id: str) -> FieldCondition:
        """Who can see a point: its uploader, plus everyone for the operator's shared corpus (user_id "")
        when VCMR_PUBLIC_CORPUS is set."""
        if settings.public_corpus:
            return FieldCondition(key="user_id", match=MatchAny(any=[user_id, ""]))
        return FieldCondition(key="user_id", match=MatchValue(value=user_id))

    def search_events(
        self,
        query_vector: np.ndarray,
        top_k: int = settings.top_k_text,
        video_id: str | None = None,
        user_id: str | None = None,
    ) -> list[dict]:
        conditions = []
        if video_id:
            conditions.append(FieldCondition(key="video_id", match=MatchValue(value=video_id)))
        if user_id:
            conditions.append(self._user_condition(user_id))
        query_filter = Filter(must=conditions) if conditions else None

        results = self.client.query_points(
            collection_name=settings.text_collection,
            query=query_vector.tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return [{"score": r.score, **r.payload} for r in results.points]

    def search_subclips(
        self,
        query_vector: np.ndarray,
        top_k: int = settings.top_k_visual,
        video_id: str | None = None,
        user_id: str | None = None,
    ) -> list[dict]:
        conditions = []
        if video_id:
            conditions.append(FieldCondition(key="video_id", match=MatchValue(value=video_id)))
        if user_id:
            conditions.append(self._user_condition(user_id))
        query_filter = Filter(must=conditions) if conditions else None

        results = self.client.query_points(
            collection_name=settings.visual_collection,
            query=query_vector.tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return [{"score": r.score, **r.payload} for r in results.points]

    # ── Scroll helpers ──────────────────────────────────────

    def get_video_events(self, video_id: str) -> list[dict]:
        """Fetch all segment payloads for a single video, sorted by start_sec."""
        vid_filter = Filter(must=[
            FieldCondition(key="video_id", match=MatchValue(value=video_id))
        ])
        result = self.client.scroll(
            collection_name=settings.text_collection,
            scroll_filter=vid_filter,
            limit=100,
            with_payload=["caption", "start_sec", "end_sec"],
            with_vectors=False,
        )
        payloads = [p.payload for p in result[0]]
        return sorted(payloads, key=lambda e: e.get("start_sec", 0))

    def scroll_all_events(self) -> list[dict]:
        """Scroll the entire text events collection and return all payloads."""
        payloads = []
        offset = None
        while True:
            result = self.client.scroll(
                collection_name=settings.text_collection,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points, offset = result
            if not points:
                break
            for p in points:
                payloads.append(p.payload)
            if offset is None:
                break
        return payloads

    # ── Video management ─────────────────────────────────────

    def list_indexed_videos(self, user_id: str | None = None, own_only: bool = False) -> list[dict]:
        """Return unique video IDs with their event/subclip counts (``own_only``: not the shared corpus)."""
        videos: dict[str, dict] = {}

        user_filter = None
        if user_id:
            condition = (FieldCondition(key="user_id", match=MatchValue(value=user_id)) if own_only
                         else self._user_condition(user_id))
            user_filter = Filter(must=[condition])

        offset = None
        while True:
            result = self.client.scroll(
                collection_name=settings.text_collection,
                scroll_filter=user_filter,
                limit=100,
                offset=offset,
                with_payload=["video_id", "event_id", "end_sec", "user_id"],
                with_vectors=False,
            )
            points, offset = result
            if not points:
                break
            for p in points:
                vid = p.payload.get("video_id", "")
                if vid not in videos:
                    videos[vid] = {"video_id": vid, "event_count": 0, "subclip_count": 0, "indexed_moments": 0, "duration_sec": 0, "status": "indexed",
                                   "owned": bool(user_id) and p.payload.get("user_id") == user_id}
                videos[vid]["event_count"] += 1
                videos[vid]["indexed_moments"] += 1
                end = p.payload.get("end_sec") or 0
                if end > videos[vid]["duration_sec"]:
                    videos[vid]["duration_sec"] = end
            if offset is None:
                break

        offset = None
        while True:
            result = self.client.scroll(
                collection_name=settings.visual_collection,
                scroll_filter=user_filter,
                limit=100,
                offset=offset,
                with_payload=["video_id"],
                with_vectors=False,
            )
            points, offset = result
            if not points:
                break
            for p in points:
                vid = p.payload.get("video_id", "")
                if vid in videos:
                    videos[vid]["subclip_count"] += 1
            if offset is None:
                break

        return list(videos.values())

    def owns_video(self, video_id: str, user_id: str) -> bool:
        """True if this user uploaded the video (its points carry exactly this user_id; shared ones carry "")."""
        if not user_id:
            return False
        f = Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=video_id)),
                         FieldCondition(key="user_id", match=MatchValue(value=user_id))])
        try:
            return self.client.count(settings.text_collection, count_filter=f, exact=True).count > 0
        except Exception:
            return False

    def delete_video(self, video_id: str, user_id: str | None = None) -> dict:
        """Remove all events and sub-clips for a video from both collections."""
        conditions = [FieldCondition(key="video_id", match=MatchValue(value=video_id))]
        if user_id:
            conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
        vid_filter = Filter(must=conditions)

        for collection in [settings.text_collection, settings.visual_collection]:
            try:
                self.client.delete(collection_name=collection, points_selector=vid_filter)
            except Exception:
                logger.exception(f"Failed to delete {video_id} from {collection}")

        logger.info(f"Deleted video {video_id} from both collections")
        return {"video_id": video_id, "status": "deleted"}
