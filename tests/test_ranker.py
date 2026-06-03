"""Tests for the FAISS ranker module."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

from backend.embedder import SentenceBERTEmbedder
from backend.ranker import FAISSRanker


class TestFAISSRanker:
    """Unit tests for FAISSRanker."""

    def setup_method(self) -> None:
        """Set up embedder and ranker instances."""
        self.embedder = SentenceBERTEmbedder()
        self.ranker = FAISSRanker()

    def test_build_index_returns_correct_type(self) -> None:
        """build_index should return a faiss.IndexFlatIP."""
        import faiss

        embeddings: np.ndarray = self.embedder.embed_batch(["Hello", "World"])
        index = self.ranker.build_index(embeddings)
        assert isinstance(index, faiss.IndexFlatIP)
        assert index.ntotal == 2

    def test_rank_returns_correct_number_of_results(self) -> None:
        """rank should return at most top_k results."""
        texts: list[str] = ["Resume A", "Resume B", "Resume C"]
        embeddings: np.ndarray = self.embedder.embed_batch(texts)
        jd_emb: np.ndarray = self.embedder.embed("Job description")
        ids: list[str] = ["a", "b", "c"]

        results: List[Dict] = self.ranker.rank(jd_emb, embeddings, ids, top_k=2)
        assert len(results) == 2

    def test_rank_results_sorted_by_score_desc(self) -> None:
        """Results should be sorted by score in descending order."""
        texts: list[str] = [
            "Python machine learning engineer with TensorFlow",
            "Italian chef specialising in pasta",
            "JavaScript React frontend developer",
        ]
        embeddings: np.ndarray = self.embedder.embed_batch(texts)
        jd_emb: np.ndarray = self.embedder.embed("ML Python developer")
        ids: list[str] = ["ml_eng", "chef", "frontend"]

        results: List[Dict] = self.ranker.rank(jd_emb, embeddings, ids, top_k=3)
        scores: list[float] = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True), "Results not sorted desc"

    def test_most_similar_resume_ranks_first(self) -> None:
        """The resume most semantically similar to the JD should rank #1."""
        resumes: list[str] = [
            "Experienced Python ML engineer with TensorFlow and Scikit-learn expertise",
            "Professional chef with 10 years in French cuisine",
            "Graphic designer skilled in Photoshop and Illustrator",
        ]
        jd: str = "Looking for a Python developer with machine learning experience"
        resume_ids: list[str] = ["ml_eng", "chef", "designer"]

        embeddings: np.ndarray = self.embedder.embed_batch(resumes)
        jd_emb: np.ndarray = self.embedder.embed(jd)

        results: List[Dict] = self.ranker.rank(jd_emb, embeddings, resume_ids, top_k=3)
        assert results[0]["id"] == "ml_eng", (
            f"Expected 'ml_eng' to rank #1, got '{results[0]['id']}'"
        )
        assert results[0]["rank"] == 1

    def test_scores_are_in_valid_range(self) -> None:
        """All scores should be between 0 and 1 (cosine similarity)."""
        texts: list[str] = ["Resume about Python", "Resume about Java"]
        embeddings: np.ndarray = self.embedder.embed_batch(texts)
        jd_emb: np.ndarray = self.embedder.embed("Python developer")
        ids: list[str] = ["py", "java"]

        results: List[Dict] = self.ranker.rank(jd_emb, embeddings, ids, top_k=2)
        for r in results:
            assert 0.0 <= r["score"] <= 1.0, f"Score {r['score']} out of [0,1] range"

    def test_top_k_clamped_to_available_resumes(self) -> None:
        """If top_k > number of resumes, return all resumes."""
        texts: list[str] = ["Resume A", "Resume B"]
        embeddings: np.ndarray = self.embedder.embed_batch(texts)
        jd_emb: np.ndarray = self.embedder.embed("Some job")
        ids: list[str] = ["a", "b"]

        results: List[Dict] = self.ranker.rank(jd_emb, embeddings, ids, top_k=10)
        assert len(results) == 2

    def test_rank_numbers_are_sequential(self) -> None:
        """Rank numbers should be 1, 2, 3, … in order."""
        texts: list[str] = ["A", "B", "C", "D"]
        embeddings: np.ndarray = self.embedder.embed_batch(texts)
        jd_emb: np.ndarray = self.embedder.embed("Query")
        ids: list[str] = ["a", "b", "c", "d"]

        results: List[Dict] = self.ranker.rank(jd_emb, embeddings, ids, top_k=4)
        ranks: list[int] = [r["rank"] for r in results]
        assert ranks == [1, 2, 3, 4]
