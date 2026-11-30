from __future__ import annotations

from collections import defaultdict

from vcmr.config import settings
from vcmr.models import RetrievalCandidate


def reciprocal_rank_fusion(
    text_hits: list[dict],
    visual_hits: list[dict],
    k: int = settings.rrf_k,
    intent: str = "hybrid",
    bm25_hits: list[dict] | None = None,
) -> list[RetrievalCandidate]:
    """Fuse text, visual, and BM25 hits using RRF on a shared timeline.

    Intent-aware weighting: visual/transcript intent boosts the relevant path.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    text_scores: dict[str, float] = defaultdict(float)
    visual_scores: dict[str, float] = defaultdict(float)
    candidate_data: dict[str, dict] = {}

    text_weight = settings.intent_text_weight if intent == "transcript" else 1.0
    visual_weight = settings.intent_visual_weight if intent == "visual" else 1.0

    # Path A: text events — key is event_id
    for rank, hit in enumerate(text_hits):
        key = hit["event_id"]
        contrib = text_weight / (k + rank + 1)
        rrf_scores[key] += contrib
        text_scores[key] += contrib
        if key not in candidate_data:
            candidate_data[key] = {
                "video_id": hit["video_id"],
                "start_sec": hit["start_sec"],
                "end_sec": hit["end_sec"],
                "event_id": hit["event_id"],
                "caption": hit.get("caption", ""),
                "transcript": hit.get("transcript", ""),
            }

    # Path B: visual sub-clips — project up to parent event
    for rank, hit in enumerate(visual_hits):
        key = hit["event_id"]
        contrib = visual_weight / (k + rank + 1)
        rrf_scores[key] += contrib
        visual_scores[key] += contrib
        if key not in candidate_data:
            candidate_data[key] = {
                "video_id": hit["video_id"],
                "start_sec": hit["start_sec"],
                "end_sec": hit["end_sec"],
                "event_id": hit["event_id"],
                "caption": "",
                "transcript": "",
            }

    # Path C: BM25 keyword hits (text-based, weighted like text path)
    if bm25_hits:
        for rank, hit in enumerate(bm25_hits):
            key = hit["event_id"]
            contrib = text_weight / (k + rank + 1)
            rrf_scores[key] += contrib
            text_scores[key] += contrib
            if key not in candidate_data:
                candidate_data[key] = {
                    "video_id": hit["video_id"],
                    "start_sec": hit["start_sec"],
                    "end_sec": hit["end_sec"],
                    "event_id": hit["event_id"],
                    "caption": hit.get("caption", ""),
                    "transcript": hit.get("transcript", ""),
                }

    candidates = []
    for key, score in sorted(rrf_scores.items(), key=lambda x: -x[1]):
        data = candidate_data[key]
        t_score = text_scores.get(key, 0.0)
        v_score = visual_scores.get(key, 0.0)
        total = t_score + v_score
        visual_ratio = v_score / total if total > 0 else 0.0

        if visual_ratio > 0.7:
            source = "visual"
        elif visual_ratio < 0.3:
            source = "text"
        else:
            source = "fused"

        candidates.append(RetrievalCandidate(
            video_id=data["video_id"],
            start_sec=data["start_sec"],
            end_sec=data["end_sec"],
            score=score,
            source=source,
            event_id=data["event_id"],
            caption=data["caption"],
            transcript=data["transcript"],
        ))

    return candidates
