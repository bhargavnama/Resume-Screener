"""Tests for the SentenceBERT embedder module."""

from __future__ import annotations

import numpy as np
import pytest

from backend.embedder import SentenceBERTEmbedder


class TestSentenceBERTEmbedder:
    """Unit tests for SentenceBERTEmbedder."""

    def setup_method(self) -> None:
        """Instantiate the singleton embedder."""
        self.embedder = SentenceBERTEmbedder()

    def test_embed_returns_correct_shape(self) -> None:
        """Single embedding should have shape (384,)."""
        embedding: np.ndarray = self.embedder.embed("Hello world")
        assert embedding.shape == (384,), f"Expected (384,), got {embedding.shape}"

    def test_embed_is_l2_normalised(self) -> None:
        """Embedding vector should have unit L2 norm."""
        embedding: np.ndarray = self.embedder.embed(
            "A software engineer with 5 years of Python experience."
        )
        norm: float = float(np.linalg.norm(embedding))
        assert abs(norm - 1.0) < 1e-5, f"L2 norm = {norm}, expected ~1.0"

    def test_embed_dtype_is_float32(self) -> None:
        """Embedding should be float32 for FAISS compatibility."""
        embedding: np.ndarray = self.embedder.embed("Test")
        assert embedding.dtype == np.float32

    def test_embed_batch_returns_correct_shape(self) -> None:
        """Batch embedding of N texts should produce (N, 384) matrix."""
        texts: list[str] = ["Hello", "World", "Test sentence"]
        embeddings: np.ndarray = self.embedder.embed_batch(texts)
        assert embeddings.shape == (3, 384), f"Expected (3, 384), got {embeddings.shape}"

    def test_embed_batch_is_l2_normalised(self) -> None:
        """All batch embeddings should have unit L2 norm."""
        texts: list[str] = ["First text", "Second text"]
        embeddings: np.ndarray = self.embedder.embed_batch(texts)
        norms: np.ndarray = np.linalg.norm(embeddings, axis=1)
        for i, norm in enumerate(norms):
            assert abs(float(norm) - 1.0) < 1e-5, (
                f"Row {i}: L2 norm = {norm}, expected ~1.0"
            )

    def test_singleton_returns_same_instance(self) -> None:
        """Multiple instantiations should return the same object."""
        embedder_a = SentenceBERTEmbedder()
        embedder_b = SentenceBERTEmbedder()
        assert embedder_a is embedder_b

    def test_similar_texts_have_high_cosine_similarity(self) -> None:
        """Semantically similar texts should have similarity > 0.5."""
        e1: np.ndarray = self.embedder.embed("Python machine learning engineer")
        e2: np.ndarray = self.embedder.embed("ML developer with Python skills")
        similarity: float = float(np.dot(e1, e2))
        assert similarity > 0.5, f"Similarity {similarity} is too low for similar texts"

    def test_dissimilar_texts_have_lower_similarity(self) -> None:
        """Semantically different texts should have lower similarity."""
        e1: np.ndarray = self.embedder.embed("Python machine learning engineer")
        e2: np.ndarray = self.embedder.embed("Italian cooking recipe for pasta")
        e_similar: np.ndarray = self.embedder.embed("ML developer with Python skills")
        sim_similar: float = float(np.dot(e1, e_similar))
        sim_dissimilar: float = float(np.dot(e1, e2))
        assert sim_similar > sim_dissimilar, (
            f"Similar pair ({sim_similar}) should beat dissimilar pair ({sim_dissimilar})"
        )
