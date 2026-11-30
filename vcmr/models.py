from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Event:
    """A variable-length coherent segment (from scene detection)."""

    video_id: str
    event_id: str
    start_sec: float
    end_sec: float
    caption: str = ""
    transcript: str = ""
    subclip_ids: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec

    @property
    def text_document(self) -> str:
        parts = []
        if self.caption:
            parts.append(f"[CAPTION] {self.caption}")
        if self.transcript:
            parts.append(f"[TRANSCRIPT] {self.transcript}")
        return " ".join(parts)


@dataclass
class SubClip:
    """A fixed-duration (~3s) sub-clip tiled within an event."""

    video_id: str
    subclip_id: str
    event_id: str
    start_sec: float
    end_sec: float
    frame_paths: list[str] = field(default_factory=list)


@dataclass
class RetrievalCandidate:
    """A candidate time window returned by retrieval/fusion."""

    video_id: str
    start_sec: float
    end_sec: float
    score: float
    source: str  # "text", "visual", or "fused"
    event_id: str | None = None
    caption: str = ""
    transcript: str = ""


@dataclass
class QueryResult:
    """Final result returned to the user."""

    video_id: str
    start_sec: float
    end_sec: float
    confidence: float
    caption: str = ""
    is_null: bool = False


@dataclass
class SearchOutcome:
    """Results plus an optional follow-up question and per-stage timings (ms)."""

    results: list[QueryResult]
    clarify: dict | None = None
    stage_ms: dict[str, float] = field(default_factory=dict)
    used_context: bool = False
    # The final ranked candidate pool (after context re-scoring, before grounding). Not sent to clients;
    # used by evaluation to read off the moment the system would pick inside a given video.
    candidates: list[RetrievalCandidate] = field(default_factory=list)
