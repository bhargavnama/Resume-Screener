"""FAISS-based cosine-similarity ranking for resumes against a job description."""

from __future__ import annotations

from typing import Dict, List

import faiss
import numpy as np


class FAISSRanker:
    """In-memory FAISS ranker using inner-product search on L2-normalised vectors.

    Because all input embeddings are L2-normalised, inner product is equivalent
    to cosine similarity, producing scores in the [0, 1] range.
    """

    @staticmethod
    def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
        """Build a FAISS inner-product index from a matrix of embeddings.

        Args:
            embeddings: L2-normalised matrix of shape ``(N, D)``.

        Returns:
            A ``faiss.IndexFlatIP`` populated with the given embeddings.
        """
        dim: int = embeddings.shape[1]
        index: faiss.IndexFlatIP = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype(np.float32))
        return index

    @staticmethod
    def rank(
        jd_embedding: np.ndarray,
        resume_embeddings: np.ndarray,
        resume_ids: List[str],
        top_k: int = 5,
    ) -> List[Dict[str, object]]:
        """Rank resumes against a job description by cosine similarity.

        Args:
            jd_embedding: L2-normalised JD vector of shape ``(D,)`` or ``(1, D)``.
            resume_embeddings: L2-normalised resume matrix of shape ``(N, D)``.
            resume_ids: Ordered list of candidate identifiers matching rows.
            top_k: Maximum number of results to return.

        Returns:
            List of dicts ``{"id": str, "score": float, "rank": int}``
            sorted by score descending.  Scores are clamped to ``[0, 1]``.
        """
        # Ensure 2-D query shape
        if jd_embedding.ndim == 1:
            jd_embedding = jd_embedding.reshape(1, -1)

        jd_embedding = jd_embedding.astype(np.float32)
        resume_embeddings = resume_embeddings.astype(np.float32)

        # Clamp top_k to the number of available resumes
        effective_k: int = min(top_k, len(resume_ids))

        index: faiss.IndexFlatIP = FAISSRanker.build_index(resume_embeddings)
        scores, indices = index.search(jd_embedding, effective_k)

        results: List[Dict[str, object]] = []
        for rank_pos in range(effective_k):
            idx: int = int(indices[0][rank_pos])
            score: float = float(np.clip(scores[0][rank_pos], 0.0, 1.0))
            results.append(
                {
                    "id": resume_ids[idx],
                    "score": round(score, 6),
                    "rank": rank_pos + 1,
                }
            )

        return results
