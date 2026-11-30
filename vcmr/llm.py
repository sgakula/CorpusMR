"""Shared Gemini call helper.

Gemini 2.5 models count "thinking" tokens against ``max_output_tokens``. With the small limits the
retrieval stages use (10-200 tokens), thinking consumed the whole budget, calls ended with
finish_reason=MAX_TOKENS and empty or cut-off text, and each caller's fallback hid the failure.

This helper disables thinking unless a stage asks for it, and records per-stage counts of calls,
truncations, empty responses, API errors and fallbacks, so evaluations report stage health instead
of failing silently. ``stage_stats()`` returns the counts.
"""
from __future__ import annotations

import json
import random
import threading
import time
from collections import Counter
from pathlib import Path

from loguru import logger

from vcmr.config import settings

_stats: Counter = Counter()
_lock = threading.Lock()
# Substrings of errors worth retrying (network drops, rate limits, server-side failures).
_TRANSIENT = ("disconnected", "timed out", "timeout", "connection", "reset", "429", "500", "502",
              "503", "504", "unavailable", "resource_exhausted", "overloaded", "internal")


def record(stage: str, outcome: str) -> None:
    """Count an outcome ("calls", "truncated", "empty", "errors", "fallback", ...) for a stage."""
    with _lock:
        _stats[(stage, outcome)] += 1


def stage_stats(reset: bool = False) -> dict[str, dict[str, int]]:
    with _lock:
        out: dict[str, dict[str, int]] = {}
        for (stage, outcome), n in sorted(_stats.items()):
            out.setdefault(stage, {})[outcome] = n
        if reset:
            _stats.clear()
    return out


class BudgetExceeded(RuntimeError):
    """Raised before a Gemini call once the spend ledger has reached settings.llm_budget_usd."""


def usage_cost(usage, batch: bool = False) -> tuple[int, int, float]:
    """(input tokens, output tokens incl. thinking, USD) for one response's usage_metadata."""
    tin = int(getattr(usage, "prompt_token_count", 0) or 0)
    tout = int(getattr(usage, "candidates_token_count", 0) or 0) + int(getattr(usage, "thoughts_token_count", 0) or 0)
    usd = (tin * settings.llm_price_input_per_m + tout * settings.llm_price_output_per_m) / 1e6
    return tin, tout, usd * (settings.llm_batch_discount if batch else 1.0)


class _Ledger:
    """Append-only spend ledger (JSONL) shared by every process, plus a hard cap.

    Each call appends {stage, model, tokens, usd}. The total is re-read from the file every few seconds
    so concurrent processes (ingestion, evaluation, the API) all respect one cap. Disabled when
    settings.llm_ledger_path is empty; the cap is off when settings.llm_budget_usd <= 0.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._known: float | None = None
        self._unsynced = 0.0
        self._read_at = 0.0

    def total(self) -> float:
        path = settings.llm_ledger_path
        if not path:
            return 0.0
        with self._lock:
            if self._known is None or time.time() - self._read_at > 5:
                tot = 0.0
                try:
                    with open(path, encoding="utf-8") as f:
                        for line in f:
                            try:
                                tot += float(json.loads(line)["usd"])
                            except Exception:
                                pass
                except FileNotFoundError:
                    pass
                self._known, self._unsynced, self._read_at = tot, 0.0, time.time()
            return self._known + self._unsynced

    def check(self, stage: str, upcoming_usd: float = 0.0) -> None:
        cap = settings.llm_budget_usd
        if cap > 0 and settings.llm_ledger_path:
            spent = self.total()
            if spent + upcoming_usd + settings.llm_budget_reserve_usd > cap:
                record(stage, "budget_blocked")
                raise BudgetExceeded(f"Gemini budget reached: ${spent:.2f} spent of ${cap:.2f} cap")

    def add(self, stage: str, model: str, tin: int, tout: int, usd: float, **extra) -> None:
        path = settings.llm_ledger_path
        if not path:
            return
        line = json.dumps({"t": round(time.time(), 1), "stage": stage, "model": model, "in": tin, "out": tout,
                           "usd": round(usd, 6), **extra})
        with self._lock:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            self._unsynced += usd

    def charge(self, stage: str, model: str, usage, batch: bool = False) -> float:
        tin, tout, usd = usage_cost(usage, batch)
        self.add(stage, model, tin, tout, usd, **({"batch": True} if batch else {}))
        return usd


ledger = _Ledger()


def thinking_config(model: str, budget: int | None = None, level: str | None = None):
    """Return (ThinkingConfig, extra output tokens) for a model family.

    Gemini 2.5 takes ``thinking_budget`` (0 disables thinking). Gemini 3.x rejects ``thinking_budget=0``
    with HTTP 400 and takes ``thinking_level`` instead; its lowest level ("minimal") is near-off but not
    off, so we add headroom to max_output_tokens (billing counts only tokens actually produced).
    """
    from google.genai import types

    if model.startswith("gemini-2."):
        b = settings.llm_thinking_budget if budget is None else budget
        return types.ThinkingConfig(thinking_budget=b), 0
    lvl = level or settings.llm_thinking_level
    return types.ThinkingConfig(thinking_level=lvl), settings.llm_output_headroom


def generate(
    client,
    stage: str,
    parts: list,
    *,
    model: str,
    max_output_tokens: int,
    temperature: float = 0.0,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
    system_instruction: str | None = None,
    allow_truncated: bool = False,
) -> str:
    """Call Gemini and return the stripped response text.

    ``parts`` may mix plain strings and ``types.Part`` objects. A truncated response returns ""
    (counted as "truncated") unless ``allow_truncated`` is set. API errors are counted and re-raised
    so callers keep their own fallback, which they should count with ``record(stage, "fallback")``.
    """
    from google.genai import types

    tc, headroom = thinking_config(model, thinking_budget, thinking_level)
    parts = [types.Part.from_text(text=p) if isinstance(p, str) else p for p in parts]
    config = types.GenerateContentConfig(
        max_output_tokens=max_output_tokens + headroom,
        temperature=temperature,
        system_instruction=system_instruction,
        thinking_config=tc,
    )
    ledger.check(stage)
    record(stage, "calls")
    attempt = 0
    while True:
        try:
            response = client.models.generate_content(
                model=model, contents=[types.Content(role="user", parts=parts)], config=config
            )
            break
        except Exception as e:
            msg = str(e).lower()
            if attempt < settings.llm_max_retries and any(t in msg for t in _TRANSIENT):
                attempt += 1
                record(stage, "retries")
                wait = min(2 ** attempt, 30) + random.random()
                logger.warning(f"[{stage}] transient error ({str(e)[:80]}); retry {attempt} in {wait:.1f}s")
                time.sleep(wait)
                continue
            record(stage, "errors")
            raise

    ledger.charge(stage, model, response.usage_metadata)
    candidate = response.candidates[0] if response.candidates else None
    finish = str(getattr(candidate, "finish_reason", "") or "")
    text = (response.text or "").strip()
    if "MAX_TOKENS" in finish:
        record(stage, "truncated")
        usage = response.usage_metadata
        logger.warning(
            f"[{stage}] hit max_output_tokens={max_output_tokens} "
            f"(thoughts={getattr(usage, 'thoughts_token_count', None)}, "
            f"output={getattr(usage, 'candidates_token_count', None)})"
        )
        if not allow_truncated:
            return ""
    if not text:
        record(stage, "empty")
    return text
