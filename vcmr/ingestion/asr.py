from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger

from vcmr.config import settings
from vcmr.models import Event


class ASREngine:
    """Extracts transcripts with timestamps using faster-whisper."""

    def __init__(self):
        self._model = None

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            self._model = WhisperModel(
                settings.whisper_model,
                device=device,
                compute_type=compute_type,
            )
            logger.info(f"Loaded faster-whisper {settings.whisper_model} on {device} ({compute_type})")

    def transcribe(self, video_path: str | Path) -> list[dict]:
        self._load_model()
        segments, info = self._model.transcribe(str(video_path), beam_size=5)
        logger.info(f"Detected language: {info.language} (prob={info.language_probability:.2f})")

        results = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                results.append({
                    "start": seg.start,
                    "end": seg.end,
                    "text": text,
                })

        logger.info(f"ASR produced {len(results)} segments")
        return results

    def assign_transcripts_to_events(
        self, transcript_segments: list[dict], events: list[Event]
    ) -> None:
        for event in events:
            parts = []
            for seg in transcript_segments:
                overlap_start = max(seg["start"], event.start_sec)
                overlap_end = min(seg["end"], event.end_sec)
                if overlap_end > overlap_start:
                    parts.append(seg["text"])
            event.transcript = " ".join(parts)
