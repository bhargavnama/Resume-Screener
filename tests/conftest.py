"""Shared pytest fixtures for the AI Resume Screener test suite."""

from __future__ import annotations

from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from backend.main import app


@pytest_asyncio.fixture
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Yield an httpx AsyncClient wired to the FastAPI app (no network)."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture(scope="session")
def sample_resume_text() -> str:
    """Return a realistic resume text for testing."""
    return (
        "John Doe\n\n"
        "Software Engineer\n\n"
        "EXPERIENCE\n"
        "Senior Software Engineer — Acme Corp (2020–Present)\n"
        "- Built ML pipelines using Python, TensorFlow, and Docker\n"
        "- Deployed microservices on AWS with Kubernetes\n"
        "- 5 years of experience in backend development\n\n"
        "EDUCATION\n"
        "M.S. Computer Science — MIT (2020)\n"
        "B.Tech Computer Science — IIT Bombay (2018)\n\n"
        "SKILLS\n"
        "Python, Java, TensorFlow, Docker, Kubernetes, AWS, SQL, FastAPI, Git, "
        "Machine Learning, Deep Learning, REST, Microservices, Linux, Agile\n"
    )


@pytest.fixture(scope="session")
def sample_jd_text() -> str:
    """Return a realistic job description for testing."""
    return (
        "Senior Python Developer\n\n"
        "We are looking for a Senior Python Developer with experience in "
        "machine learning, deep learning, and cloud infrastructure. "
        "The ideal candidate has 3+ years of experience with Python, "
        "TensorFlow or PyTorch, and deployment on AWS or GCP. "
        "Experience with Docker, Kubernetes, and CI/CD is a plus.\n\n"
        "Requirements:\n"
        "- Strong Python skills\n"
        "- Experience with ML frameworks\n"
        "- Familiarity with cloud platforms\n"
        "- Knowledge of containerisation and orchestration\n"
    )
