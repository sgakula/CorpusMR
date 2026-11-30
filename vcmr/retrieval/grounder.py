from __future__ import annotations

import json
import re
from pathlib import Path

from loguru import logger

from vcmr import llm
from vcmr.config import settings
from vcmr.models import QueryResult, RetrievalCandidate

GROUNDING_PROMPT = """You are a temporal grounding expert. Given a text query and a video clip, identify the EXACT start and end timestamps where the queried moment occurs.

Query: "{query}"

The video clip runs from {start:.1f}s to {end:.1f}s (duration: {duration:.1f}s).

Watch the video carefully and identify the precise timestamps where the query is best answered. The moment should be as tight as possible — only the seconds where the described action/object is visible.

Rules:
- Start and end must be within [{start:.1f}, {end:.1f}]
- Match the natural duration of the described event (may be 5-60+ seconds for long activities)
- Do NOT over-trim: if the action spans 30 seconds, return 30 seconds
- If the query matches the entire clip, return the full range
- If unsure, return the full range

Respond with ONLY a JSON object: {{"start": <float>, "end": <float>}}"""

GROUNDING_PROMPT_TEXT = """You are a temporal grounding expert. Given a text query and a caption describing a video event, estimate where within the event the queried moment most likely occurs.

Query: "{query}"
Caption: "{caption}"

The event runs from {start:.1f}s to {end:.1f}s (duration: {duration:.1f}s).

Estimate the start/end timestamps within this event where the query is answered. Match the natural duration — do not over-trim long activities. Consider which part of the caption best matches the query.

Respond with ONLY a JSON object: {{"start": <float>, "end": <float>}}"""


GROUNDING_PROMPT_EXPAND = """You are a temporal grounding expert. A search returned one event of a video for a text query. Below are
that event (marked >>) and the events around it, each with its time span and a caption.

Query: "{query}"

Events:
{events}

The described moment may cover only part of the marked event, or continue into adjacent events when they show the
same activity. Return the start and end of the whole described moment. The span must include at least part of the
marked event and stay within [{lo:.1f}, {hi:.1f}].

Respond with ONLY a JSON object: {{"start": <float>, "end": <float>}}"""


class TemporalGrounder:
    """Trims a candidate window to precise start/end timestamps.

    Strategies (in order of preference):
    1. LLM-video: send video clip to Gemini for precise grounding
    2. LLM-text: use caption + query to estimate timestamps
    3. Heuristic: trim to center 60% (fallback)
    """

    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def ground(
        self,
        candidate: RetrievalCandidate,
        query: str = "",
        neighbours: list[dict] | None = None,
    ) -> QueryResult:
        """Tighten (or, with ``neighbours`` = the video's events around the candidate, also expand) its bounds."""
        duration = candidate.end_sec - candidate.start_sec

        if neighbours and query and settings.gemini_api_key:
            try:
                grounded = self._ground_expand(candidate, query, neighbours)
                if grounded:
                    return grounded
            except Exception as e:
                logger.warning(f"LLM expand grounding failed: {e}")
            return self._as_result(candidate)

        if duration <= 6.0:
            return self._as_result(candidate)

        if query and settings.gemini_api_key:
            try:
                grounded = self._ground_with_llm(candidate, query)
                if grounded:
                    return grounded
            except Exception as e:
                logger.warning(f"LLM grounding failed: {e}")

        return self._heuristic_ground(candidate)

    def _ground_with_llm(
        self, candidate: RetrievalCandidate, query: str
    ) -> QueryResult | None:
        """Use Gemini to estimate precise timestamps from caption + query."""
        duration = candidate.end_sec - candidate.start_sec

        prompt = GROUNDING_PROMPT_TEXT.format(
            query=query,
            caption=candidate.caption,
            start=candidate.start_sec,
            end=candidate.end_sec,
            duration=duration,
        )

        text = llm.generate(
            self._get_client(), "ground_text", [prompt],
            model=settings.reranker_llm_model, max_output_tokens=50, temperature=0.0,
        )
        result = self._parse_grounding_response(text, candidate)
        if result is None:
            llm.record("ground_text", "fallback")
        return result

    def _ground_expand(self, candidate: RetrievalCandidate, query: str, neighbours: list[dict]) -> QueryResult | None:
        k = settings.ground_expand_neighbours
        evs = sorted(neighbours, key=lambda e: float(e.get("start_sec", 0.0)))
        idx = min(range(len(evs)), key=lambda i: abs(float(evs[i].get("start_sec", 0.0)) - candidate.start_sec))
        window = evs[max(0, idx - k): idx + k + 1]
        lines = []
        for e in window:
            st, en = float(e.get("start_sec", 0.0)), float(e.get("end_sec", 0.0))
            mark = ">>" if e is evs[idx] else "  "
            lines.append(f"{mark} [{st:.1f}s - {en:.1f}s] {(e.get('caption') or '').strip()[:300]}")
        lo = min(candidate.start_sec, float(window[0].get("start_sec", candidate.start_sec)))
        hi = max(candidate.end_sec, float(window[-1].get("end_sec", candidate.end_sec)))
        prompt = GROUNDING_PROMPT_EXPAND.format(query=query, events="\n".join(lines), lo=lo, hi=hi)
        text = llm.generate(self._get_client(), "ground_expand", [prompt],
                            model=settings.reranker_llm_model, max_output_tokens=50, temperature=0.0)
        try:
            m = re.search(r'\{[^}]+\}', text or "")
            d = json.loads(m.group()) if m else None
            start, end = max(float(d["start"]), lo), min(float(d["end"]), hi)
        except Exception:
            llm.record("ground_expand", "fallback")
            return None
        if end <= start or end <= candidate.start_sec or start >= candidate.end_sec:  # must overlap the candidate
            llm.record("ground_expand", "fallback")
            return None
        return QueryResult(video_id=candidate.video_id, start_sec=round(start, 2), end_sec=round(end, 2),
                           confidence=candidate.score, caption=candidate.caption)

    def _ground_with_video(
        self, candidate: RetrievalCandidate, query: str, video_path: Path
    ) -> QueryResult | None:
        """Use Gemini with actual video clip for precise grounding."""
        import subprocess
        from google.genai import types

        duration = candidate.end_sec - candidate.start_sec
        try:
            result = subprocess.run(
                [
                    "ffmpeg", "-ss", str(candidate.start_sec),
                    "-i", str(video_path),
                    "-t", str(min(duration, 30.0)),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "28", "-an",
                    "-vf", "scale='min(640,iw)':-2",
                    "-movflags", "+frag_keyframe+empty_moov",
                    "-f", "mp4", "pipe:1",
                ],
                capture_output=True, timeout=30,
            )
            if result.returncode != 0 or not result.stdout:
                return None
        except Exception:
            return None

        prompt = GROUNDING_PROMPT.format(
            query=query,
            start=candidate.start_sec,
            end=candidate.end_sec,
            duration=duration,
        )

        parts = [
            types.Part.from_bytes(data=result.stdout, mime_type="video/mp4"),
            prompt,
        ]

        text = llm.generate(
            self._get_client(), "ground_video", parts,
            model=settings.reranker_llm_model, max_output_tokens=50, temperature=0.0,
        )
        grounded = self._parse_grounding_response(text, candidate)
        if grounded is None:
            llm.record("ground_video", "fallback")
        return grounded

    def _parse_grounding_response(
        self, text: str, candidate: RetrievalCandidate
    ) -> QueryResult | None:
        try:
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            json_match = re.search(r'\{[^}]+\}', text)
            if not json_match:
                return None

            parsed = json.loads(json_match.group())
            start = float(parsed["start"])
            end = float(parsed["end"])

            start = max(start, candidate.start_sec)
            end = min(end, candidate.end_sec)
            if end <= start:
                return None

            return QueryResult(
                video_id=candidate.video_id,
                start_sec=round(start, 2),
                end_sec=round(end, 2),
                confidence=candidate.score,
                caption=candidate.caption,
            )
        except Exception:
            return None

    def _heuristic_ground(self, candidate: RetrievalCandidate) -> QueryResult:
        """Fallback: return the ingested segment window unchanged."""
        return self._as_result(candidate)

    @staticmethod
    def _as_result(candidate: RetrievalCandidate) -> QueryResult:
        return QueryResult(
            video_id=candidate.video_id,
            start_sec=candidate.start_sec,
            end_sec=candidate.end_sec,
            confidence=candidate.score,
            caption=candidate.caption,
        )
