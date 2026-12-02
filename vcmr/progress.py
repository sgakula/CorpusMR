"""Which stage a running search is in, for the web UI's progress display (GET /query/progress/{id}).

The API sets a callback for the search it is about to run; ``stage()`` is a no-op everywhere else (evaluation, scripts).
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Callable

callback: ContextVar[Callable[[str], None] | None] = ContextVar("progress_callback", default=None)


def stage(name: str) -> None:
    cb = callback.get()
    if cb:
        cb(name)
