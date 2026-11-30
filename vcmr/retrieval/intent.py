from __future__ import annotations

import functools

from loguru import logger

from vcmr import llm
from vcmr.config import settings

INTENT_PROMPT = """Classify this video search query into exactly one category.

Categories:
- "visual": query describes appearance, objects, colors, scenes, actions visible on screen (e.g. "a red car", "person holding a glass", "sunset over ocean")
- "transcript": query references spoken words, dialogue, names, or narration (e.g. "talking about money", "says hello", "mentions Billy")
- "hybrid": query involves both visual and spoken elements (e.g. "person saying goodbye while waving")

Query: "{query}"

Respond with ONLY one word: visual, transcript, or hybrid"""


class IntentClassifier:
    def __init__(self, model: str = settings.intent_model):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
            logger.info(f"Initialized intent classifier (model={self.model})")
        return self._client

    @functools.lru_cache(maxsize=256)
    def classify(self, query: str) -> str:
        if not settings.gemini_api_key:
            return "hybrid"

        try:
            result = llm.generate(
                self._get_client(), "intent", [INTENT_PROMPT.format(query=query)],
                model=self.model, max_output_tokens=10, temperature=0.0,
            ).lower().strip(" .\"'")
            if result in ("visual", "transcript", "hybrid"):
                logger.info(f"Intent classified: '{query}' -> {result}")
                return result

            llm.record("intent", "fallback")
            logger.warning(f"Unexpected intent response: '{result}', defaulting to hybrid")
            return "hybrid"

        except Exception as e:
            llm.record("intent", "fallback")
            logger.warning(f"Intent classification failed: {e}")
            return "hybrid"
