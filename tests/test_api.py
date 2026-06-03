"""Async API tests for all three FastAPI endpoints using httpx."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest


@pytest.mark.asyncio
class TestEmbedEndpoint:
    """Tests for POST /embed."""

    async def test_embed_valid_resume(self, async_client: Any) -> None:
        """Valid resume text should return a 384-dim embedding."""
        response = await async_client.post(
            "/embed",
            json={"text": "Python developer with 5 years experience", "type": "resume"},
        )
        assert response.status_code == 200
        data: Dict = response.json()
        assert len(data["embedding"]) == 384
        assert data["token_count"] > 0

    async def test_embed_valid_jd(self, async_client: Any) -> None:
        """Valid JD text should return a 384-dim embedding."""
        response = await async_client.post(
            "/embed",
            json={"text": "Looking for a senior ML engineer", "type": "jd"},
        )
        assert response.status_code == 200
        assert len(response.json()["embedding"]) == 384

    async def test_embed_empty_text_returns_422(self, async_client: Any) -> None:
        """Empty text should trigger a 422 validation error."""
        response = await async_client.post(
            "/embed",
            json={"text": "", "type": "resume"},
        )
        assert response.status_code == 422

    async def test_embed_whitespace_text_returns_422(self, async_client: Any) -> None:
        """Whitespace-only text should trigger a 422 validation error."""
        response = await async_client.post(
            "/embed",
            json={"text": "   ", "type": "resume"},
        )
        assert response.status_code == 422

    async def test_embed_invalid_type_returns_422(self, async_client: Any) -> None:
        """Invalid type value should trigger a 422 validation error."""
        response = await async_client.post(
            "/embed",
            json={"text": "Some text", "type": "invalid"},
        )
        assert response.status_code == 422

    async def test_embed_missing_fields_returns_422(self, async_client: Any) -> None:
        """Missing required fields should trigger a 422 validation error."""
        response = await async_client.post("/embed", json={})
        assert response.status_code == 422


@pytest.mark.asyncio
class TestRankEndpoint:
    """Tests for POST /rank."""

    async def test_rank_returns_sorted_results(self, async_client: Any) -> None:
        """Should rank resumes by similarity and return sorted results."""
        resumes: List[Dict[str, str]] = [
            {
                "id": "ml_eng",
                "text": "Experienced Python ML engineer with TensorFlow and deep learning expertise",
            },
            {
                "id": "chef",
                "text": "Professional chef with 10 years experience in Italian cuisine and pastry",
            },
            {
                "id": "designer",
                "text": "Graphic designer skilled in Adobe Photoshop Illustrator and branding",
            },
        ]
        response = await async_client.post(
            "/rank",
            json={
                "jd_text": "Looking for a Python developer with machine learning experience",
                "resumes": resumes,
                "top_k": 3,
            },
        )
        assert response.status_code == 200
        data: List[Dict] = response.json()
        assert len(data) == 3
        # ML engineer should rank first
        assert data[0]["id"] == "ml_eng"
        assert data[0]["rank"] == 1
        # Scores should be descending
        scores: list[float] = [d["score"] for d in data]
        assert scores == sorted(scores, reverse=True)

    async def test_rank_top_k_limits_results(self, async_client: Any) -> None:
        """top_k should limit the number of returned results."""
        resumes: List[Dict[str, str]] = [
            {"id": f"r{i}", "text": f"Resume content number {i}"} for i in range(5)
        ]
        response = await async_client.post(
            "/rank",
            json={
                "jd_text": "Software engineer",
                "resumes": resumes,
                "top_k": 2,
            },
        )
        assert response.status_code == 200
        assert len(response.json()) == 2

    async def test_rank_empty_resumes_returns_422(self, async_client: Any) -> None:
        """Empty resumes list should trigger validation error."""
        response = await async_client.post(
            "/rank",
            json={"jd_text": "Some job", "resumes": [], "top_k": 5},
        )
        assert response.status_code == 422

    async def test_rank_invalid_top_k_returns_422(self, async_client: Any) -> None:
        """top_k outside [1, 20] should trigger validation error."""
        response = await async_client.post(
            "/rank",
            json={
                "jd_text": "Some job",
                "resumes": [{"id": "r1", "text": "Resume"}],
                "top_k": 0,
            },
        )
        assert response.status_code == 422

        response = await async_client.post(
            "/rank",
            json={
                "jd_text": "Some job",
                "resumes": [{"id": "r1", "text": "Resume"}],
                "top_k": 21,
            },
        )
        assert response.status_code == 422


@pytest.mark.asyncio
class TestSummariseEndpoint:
    """Tests for POST /summarise."""

    async def test_summarise_returns_profile(
        self, async_client: Any, sample_resume_text: str
    ) -> None:
        """Valid resume should return a structured profile."""
        response = await async_client.post(
            "/summarise",
            json={
                "resume_text": sample_resume_text,
                "candidate_id": "test_candidate",
            },
        )
        assert response.status_code == 200
        data: Dict = response.json()
        assert data["candidate_id"] == "test_candidate"
        assert isinstance(data["skills"], list)
        assert len(data["skills"]) > 0
        assert isinstance(data["education"], list)
        assert isinstance(data["summary"], str)
        assert len(data["summary"]) > 0

    async def test_summarise_detects_skills(
        self, async_client: Any, sample_resume_text: str
    ) -> None:
        """Rule-based summariser should detect known skills."""
        response = await async_client.post(
            "/summarise",
            json={
                "resume_text": sample_resume_text,
                "candidate_id": "skill_test",
            },
        )
        assert response.status_code == 200
        skills: List[str] = response.json()["skills"]
        # The sample resume mentions Python and TensorFlow
        skill_lower: list[str] = [s.lower() for s in skills]
        assert "python" in skill_lower, f"Python not found in {skills}"

    async def test_summarise_detects_experience_years(
        self, async_client: Any, sample_resume_text: str
    ) -> None:
        """Should detect '5 years' from the sample resume."""
        response = await async_client.post(
            "/summarise",
            json={
                "resume_text": sample_resume_text,
                "candidate_id": "exp_test",
            },
        )
        assert response.status_code == 200
        exp: int | None = response.json()["experience_years"]
        assert exp is not None
        assert exp == 5

    async def test_summarise_empty_text_returns_422(self, async_client: Any) -> None:
        """Empty resume text should trigger validation error."""
        response = await async_client.post(
            "/summarise",
            json={"resume_text": "", "candidate_id": "test"},
        )
        assert response.status_code == 422

    async def test_summarise_missing_candidate_id_returns_422(
        self, async_client: Any
    ) -> None:
        """Missing candidate_id should trigger validation error."""
        response = await async_client.post(
            "/summarise",
            json={"resume_text": "Some resume text here"},
        )
        assert response.status_code == 422
