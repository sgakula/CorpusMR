from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import cv2
from loguru import logger

from vcmr import llm
from vcmr.config import settings
from vcmr.models import RetrievalCandidate


def _tokenizer_limit(model_name: str, fallback: int = 512) -> int:
    """The model's maximum input length in tokens, as its tokenizer declares it."""
    try:
        from transformers import AutoTokenizer

        limit = int(AutoTokenizer.from_pretrained(model_name).model_max_length)
        return limit if 0 < limit < 1_000_000 else fallback  # some tokenizers report a huge sentinel
    except Exception:
        return fallback


class TextReranker:
    """Stage-1 reranker: cheap text cross-encoder to cut candidates."""

    def __init__(self, model_name: str = settings.reranker_model):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            # Never exceed the model's own limit: bge-reranker-base takes 512 tokens, and a longer
            # query + caption + transcript overran its position table (CUDA index-out-of-bounds crash).
            max_len = min(1024, _tokenizer_limit(self.model_name))
            self._model = CrossEncoder(self.model_name, max_length=max_len)
            logger.info(f"Loaded text reranker: {self.model_name} (max_length={max_len})")

    def score(self, query: str, candidates: list[RetrievalCandidate]) -> list[float]:
        """Cross-encoder relevance of each candidate's caption + transcript to the query (no reordering)."""
        if not candidates:
            return []
        self._load_model()
        pairs = [(query, c.caption + " " + c.transcript) for c in candidates]
        return [float(s) for s in self._model.predict(pairs)]

    def rerank(
        self, query: str, candidates: list[RetrievalCandidate], top_k: int = settings.rerank_stage1_keep
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []

        self._load_model()

        text_candidates = [c for c in candidates if c.source != "visual"]
        visual_candidates = [c for c in candidates if c.source == "visual"]

        if text_candidates:
            pairs = [(query, c.caption + " " + c.transcript) for c in text_candidates]
            scores = self._model.predict(pairs)
            for c, s in zip(text_candidates, scores):
                c.score = float(s)

        if visual_candidates:
            pairs = [(query, c.caption + " " + c.transcript) for c in visual_candidates]
            scores = self._model.predict(pairs)
            for c, s in zip(visual_candidates, scores):
                text_score = float(s)
                c.score = max(c.score, text_score)

        all_candidates = text_candidates + visual_candidates
        all_candidates.sort(key=lambda c: c.score, reverse=True)
        return all_candidates[:top_k]


RERANK_PROMPT = """You are a video moment retrieval judge. Given a text query and frames from a video clip, rate how well the clip matches the query.

Query: "{query}"

Score this clip from 0.0 to 1.0:
- 1.0 = the query action/object is clearly happening in these frames
- 0.5 = partially related but not a direct match
- 0.0 = completely unrelated

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<brief explanation>"}}"""


class VideoLLMReranker:
    """Stage-2 reranker: Gemini scores query vs actual clip pixels."""

    def __init__(self, model: str = settings.reranker_llm_model):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
            logger.info(f"Initialized Gemini reranker (model={self.model})")
        return self._client

    @staticmethod
    def _extract_frames(
        video_path: str | Path, start_sec: float, end_sec: float, n_frames: int = 3
    ) -> list[bytes]:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            return []

        duration = end_sec - start_sec
        step = max(duration / (n_frames + 1), 1.0 / fps)

        frames = []
        for i in range(1, n_frames + 1):
            t = start_sec + i * step
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ret, frame = cap.read()
            if ret:
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                frames.append(buf.tobytes())
        cap.release()
        return frames

    def score_candidate(
        self, query: str, candidate: RetrievalCandidate, video_path: str | Path
    ) -> float:
        frames = self._extract_frames(video_path, candidate.start_sec, candidate.end_sec)
        if not frames:
            return candidate.score

        client = self._get_client()
        try:
            import re

            from google.genai import types

            parts: list = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in frames]
            parts.append(RERANK_PROMPT.format(query=query))

            text = llm.generate(
                client, "rerank_vlm", parts,
                model=self.model, max_output_tokens=100, temperature=0.0,
            )
            # Extract score from response — handle various formats
            json_match = re.search(r'\{[^}]+\}', text)
            if json_match:
                parsed = json.loads(json_match.group())
                return float(parsed["score"])
            # Fallback: find any float between 0 and 1
            float_match = re.search(r'\b(0\.\d+|1\.0|0|1)\b', text)
            if float_match:
                return float(float_match.group())
            llm.record("rerank_vlm", "fallback")
            return candidate.score

        except Exception as e:
            llm.record("rerank_vlm", "fallback")
            logger.warning(f"Gemini rerank failed for {candidate.event_id}: {e}")
            return candidate.score

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        video_dir: str | Path = settings.video_dir,
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []

        video_dir = Path(video_dir)
        logger.info(f"Stage-2 Gemini rerank: {len(candidates)} candidates")

        def _find_video(video_id: str) -> Path | None:
            for ext in (".mp4", ".mkv", ".avi", ".mov", ".webm"):
                p = video_dir / f"{video_id}{ext}"
                if p.exists():
                    return p
            return None

        def _score_one(candidate: RetrievalCandidate) -> None:
            video_path = _find_video(candidate.video_id)
            if video_path:
                candidate.score = self.score_candidate(query, candidate, video_path)
            else:
                llm.record("rerank_vlm", "video_not_found")
                logger.warning(f"Video file not found for {candidate.video_id}, keeping text score")

        max_workers = min(settings.reranker_llm_max_workers, len(candidates))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(_score_one, candidates))

        candidates.sort(key=lambda c: c.score, reverse=True)
        logger.info(f"Stage-2 reranked: top score={candidates[0].score:.3f}")
        return candidates
