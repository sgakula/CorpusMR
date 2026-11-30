from __future__ import annotations

import json
import functools

from loguru import logger

from vcmr import llm
from vcmr.config import settings

DECOMPOSE_PROMPT = """You are a video search query analyzer. Break this complex query into independent search sub-queries.

Rules:
- Only decompose if the query has 2+ distinct searchable aspects (object + action, person + setting, etc.)
- Each sub-query should be independently searchable
- Keep sub-queries short (2-5 words each)
- Return 2-4 sub-queries maximum
- If the query is already simple (1 aspect), return it unchanged as a single-item list

Examples:
- "man in suit drinking wine near fireplace" → ["man drinking wine", "wine glass held in hand", "fireplace in room", "man wearing dark suit"]
- "woman cooking pasta in kitchen" → ["woman cooking pasta", "pasta on stove", "kitchen setting"]
- "car chase on highway" → ["car chase", "cars on highway"]
- "a red mug" → ["a red mug"]
- "man holding glass" → ["man holding glass"]

Query: "{query}"

Respond with ONLY a JSON array of strings, nothing else."""


class QueryDecomposer:
    def __init__(self, model: str = settings.intent_model):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
            logger.info(f"Initialized query decomposer (model={self.model})")
        return self._client

    @functools.lru_cache(maxsize=256)
    def decompose(self, query: str) -> list[str]:
        if not settings.query_decomposition_enabled:
            return [query]

        word_count = len(query.strip().split())
        if word_count <= 3:
            return [query]

        try:
            text = llm.generate(
                self._get_client(), "decompose", [DECOMPOSE_PROMPT.format(query=query)],
                model=self.model, max_output_tokens=200, temperature=0.0,
            )
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

            sub_queries = json.loads(text)
            if isinstance(sub_queries, list) and len(sub_queries) >= 1:
                sub_queries = [q.strip() for q in sub_queries if q.strip()][:4]
                if len(sub_queries) > 1:
                    logger.info(f"Decomposed '{query}' → {sub_queries}")
                    return sub_queries

            return [query]

        except Exception as e:
            llm.record("decompose", "fallback")
            logger.warning(f"Query decomposition failed: {e}")
            return [query]
