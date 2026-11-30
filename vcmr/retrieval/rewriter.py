from __future__ import annotations

from loguru import logger

from vcmr import llm
from vcmr.config import settings

HYDE_VISUAL_PROMPT = """Given the search query below, write a brief visual description (1-2 sentences) of what a matching video clip would look like. Describe only visual appearance: objects, colors, actions, setting, people, clothing.

Query: "{query}"

Visual description:"""

HYDE_TRANSCRIPT_PROMPT = """Given the search query below, write a brief snippet of dialogue or narration (1-2 sentences) that you would expect to hear in a matching video clip.

Query: "{query}"

Transcript snippet:"""

HYDE_HYBRID_PROMPT = """Given the search query below, write a brief description of a matching video clip. Include both what is visually happening AND what is being said. Keep it to 2-3 sentences.

Query: "{query}"

Description:"""


class QueryRewriter:
    def __init__(self, model: str = settings.rewriter_model):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
            logger.info(f"Initialized query rewriter (model={self.model})")
        return self._client

    def rewrite_hyde(self, query: str, intent: str = "hybrid") -> str:
        if not settings.gemini_api_key:
            return query

        if intent == "visual":
            prompt = HYDE_VISUAL_PROMPT.format(query=query)
        elif intent == "transcript":
            prompt = HYDE_TRANSCRIPT_PROMPT.format(query=query)
        else:
            prompt = HYDE_HYBRID_PROMPT.format(query=query)

        try:
            rewritten = llm.generate(
                self._get_client(), "rewrite", [prompt],
                model=self.model, max_output_tokens=150, temperature=0.3,
            )
            if rewritten:
                logger.info(f"HyDE rewrite ({intent}): '{query}' -> '{rewritten[:80]}...'")
                return rewritten

            llm.record("rewrite", "fallback")
            return query

        except Exception as e:
            llm.record("rewrite", "fallback")
            logger.warning(f"Query rewrite failed: {e}")
            return query
