from typing import Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    # Answer to the follow-up question: what happened just before (or after) the moment.
    context: str | None = None
    context_relation: Literal["before", "after"] | None = None
    # Client-chosen ID under which GET /query/progress/{id} reports this search's stages.
    progress_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class ClarifyHint(BaseModel):
    video_id: str
    start_sec: float
    end_sec: float
    before: str = ""
    after: str = ""


class ClarifyPrompt(BaseModel):
    question: str
    relations: list[str]
    reason: str
    margin: float
    suggested: bool = True
    hints: list[ClarifyHint] = []


class MomentResult(BaseModel):
    video_id: str
    start_sec: float
    end_sec: float
    confidence: float
    caption: str = ""
    is_null: bool = False


class QueryResponse(BaseModel):
    query: str
    results: list[MomentResult]
    is_null: bool = False
    clarify: ClarifyPrompt | None = None
    used_context: bool = False
    stage_ms: dict[str, float] = {}
    backend: str = ""
