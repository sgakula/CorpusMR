from __future__ import annotations

import json
import random
import re
from collections import defaultdict

from loguru import logger

from vcmr import llm
from vcmr.config import settings

VIDEO_SELECTOR_PROMPT = """You are a video retrieval expert. A user is searching for a specific moment in a video corpus.

Query: "{query}"

Below are {n} candidate videos with their content described by segment captions in temporal order. The videos are listed in RANDOM ORDER — do not use position as a signal.

{video_blocks}

Which video(s) most likely contain the moment described in the query? Base your decision only on the caption content, not the order listed.
Return ONLY a JSON array of video IDs ordered by relevance (most likely first). Select at most {output_k}.
Example: ["video_id_1", "video_id_2"]"""


class VideoSelector:
    """Stage 1.5: Uses Gemini to pick the best candidate videos from BGE pre-selection.

    BGE retrieves top-10 candidate videos by aggregating segment scores.
    Gemini reads all captions for each video and picks the top-2 most likely
    to contain the query — leveraging its multimodal pre-training for
    semantic disambiguation that pure text embeddings struggle with.
    """

    def __init__(self, model: str = settings.reranker_llm_model):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def select(
        self,
        query: str,
        candidate_videos: list[str],
        store,
        text_hits: list[dict] | None = None,
        output_k: int = settings.video_selector_output_k,
    ) -> list[str]:
        """Ask Gemini to pick the best output_k videos from candidates.

        If text_hits is provided (pre-scored BGE hits sorted by relevance descending),
        uses the top-8 most query-relevant captions per video instead of the first-8
        chronologically. Falls back to BGE top-output_k ranking if Gemini fails.
        """
        if not candidate_videos:
            return candidate_videos

        candidate_set = set(candidate_videos)
        video_captions: dict[str, str] = {}

        if text_hits:
            video_top_caps: dict[str, list[str]] = defaultdict(list)
            for hit in text_hits:
                vid = hit.get("video_id", "")
                cap = hit.get("caption") or hit.get("text", "")
                if vid in candidate_set and cap and len(video_top_caps[vid]) < 8:
                    video_top_caps[vid].append(cap)
            for vid in candidate_videos:
                caps = video_top_caps.get(vid, [])
                if not caps:
                    events = store.get_video_events(vid)
                    caps = [e["caption"] for e in events if e.get("caption")][:8]
                video_captions[vid] = " | ".join(caps) if caps else "(no description available)"
        else:
            for vid in candidate_videos:
                events = store.get_video_events(vid)
                caps = [e["caption"] for e in events if e.get("caption")][:8]
                video_captions[vid] = " | ".join(caps) if caps else "(no description available)"

        shuffled = list(candidate_videos)
        random.shuffle(shuffled)
        video_blocks = "\n\n".join(
            f"[Video {i + 1} | ID: {vid}]\n{video_captions[vid]}"
            for i, vid in enumerate(shuffled)
        )
        prompt = VIDEO_SELECTOR_PROMPT.format(
            query=query,
            n=len(candidate_videos),
            video_blocks=video_blocks,
            output_k=output_k,
        )

        try:
            text = llm.generate(
                self._get_client(), "video_select", [prompt],
                model=self.model, max_output_tokens=150, temperature=0.0,
            )
            match = re.search(r'\[.*?\]', text, re.DOTALL)
            if match:
                ids = json.loads(match.group())
                valid = [v for v in ids if v in candidate_set]
                if valid:
                    logger.info(f"Gemini video selector: {valid}")
                    return valid
        except Exception as e:
            logger.warning(f"Video selector failed: {e}, falling back to BGE ranking")

        llm.record("video_select", "fallback")
        return candidate_videos[:output_k]
