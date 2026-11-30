from __future__ import annotations

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from vcmr.config import settings
from vcmr.models import Event


class TextEmbedder:
    """Embeds event text documents using a sentence-transformer model."""

    def __init__(self, model_name: str = settings.text_embed_model):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded text embedder: {self.model_name}")

    def embed_text(self, text: str) -> np.ndarray:
        self._load_model()
        return self._model.encode(text, normalize_embeddings=True).astype(np.float32)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self._load_model()
        return self._model.encode(
            texts, normalize_embeddings=True, batch_size=batch_size
        ).astype(np.float32)

    def embed_events(self, events: list[Event]) -> dict[str, np.ndarray]:
        texts = [e.text_document for e in events]
        embeddings = self.embed_texts(texts)
        results = {}
        for event, emb in zip(events, embeddings):
            results[event.event_id] = emb
        logger.info(f"Embedded {len(results)} events")
        return results

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_text(query)
