"""SentenceBERT embedding logic — singleton model loader."""

from __future__ import annotations

import threading
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME: str = "all-MiniLM-L6-v2"
_EMBEDDING_DIM: int = 384


class SentenceBERTEmbedder:
    """Thread-safe singleton wrapper around a SentenceTransformer model.

    The model is loaded once on first instantiation and reused across
    all subsequent calls, keeping memory usage constant.
    """

    _instance: "SentenceBERTEmbedder | None" = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "SentenceBERTEmbedder":
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._model = SentenceTransformer(_MODEL_NAME)
                    cls._instance = instance
        return cls._instance

    # ── Public API ────────────────────────────────────────────────────

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text string.

        Args:
            text: Input text to encode.

        Returns:
            L2-normalised embedding vector of shape ``(384,)``.
        """
        embedding: np.ndarray = self._model.encode(
            text, normalize_embeddings=True, show_progress_bar=False
        )
        return embedding.astype(np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of text strings.

        Args:
            texts: List of input texts to encode.

        Returns:
            L2-normalised embedding matrix of shape ``(N, 384)``.
        """
        embeddings: np.ndarray = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32
        )
        return embeddings.astype(np.float32)

    @staticmethod
    def dimension() -> int:
        """Return the embedding dimensionality."""
        return _EMBEDDING_DIM
