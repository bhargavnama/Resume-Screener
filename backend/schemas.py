"""Pydantic v2 request/response models for the AI Resume Screener API."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


# ── Enums ────────────────────────────────────────────────────────────────────

class TextType(str, Enum):
    """Allowed document types for the /embed endpoint."""
    resume = "resume"
    jd = "jd"


# ── /embed ───────────────────────────────────────────────────────────────────

class EmbedRequest(BaseModel):
    """Request body for POST /embed."""
    text: str = Field(..., min_length=1, description="Text to embed.")
    type: TextType = Field(..., description="Document type: 'resume' or 'jd'.")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain non-whitespace characters")
        return v


class EmbedResponse(BaseModel):
    """Response body for POST /embed."""
    embedding: List[float] = Field(..., description="384-dim L2-normalised vector.")
    token_count: int = Field(..., ge=0, description="Approximate token count.")


# ── /rank ────────────────────────────────────────────────────────────────────

class ResumeItem(BaseModel):
    """A single resume payload inside a rank request."""
    id: str = Field(..., min_length=1, description="Unique candidate identifier.")
    text: str = Field(..., min_length=1, description="Full resume text.")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain non-whitespace characters")
        return v


class RankRequest(BaseModel):
    """Request body for POST /rank."""
    jd_text: str = Field(..., min_length=1, description="Job description text.")
    resumes: List[ResumeItem] = Field(
        ..., min_length=1, description="List of resumes to rank."
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top results.")

    @field_validator("jd_text")
    @classmethod
    def jd_text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("jd_text must contain non-whitespace characters")
        return v


class RankResult(BaseModel):
    """A single ranked candidate in the /rank response."""
    id: str
    score: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity score.")
    rank: int = Field(..., ge=1)


# ── /summarise ───────────────────────────────────────────────────────────────

class SummariseRequest(BaseModel):
    """Request body for POST /summarise."""
    resume_text: str = Field(..., min_length=1, description="Full resume text.")
    candidate_id: str = Field(..., min_length=1, description="Candidate identifier.")

    @field_validator("resume_text")
    @classmethod
    def resume_text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("resume_text must contain non-whitespace characters")
        return v


class SummariseResponse(BaseModel):
    """Structured candidate profile returned by POST /summarise."""
    candidate_id: str
    name: Optional[str] = None
    skills: List[str] = Field(default_factory=list)
    experience_years: Optional[int] = None
    education: List[str] = Field(default_factory=list)
    summary: str = ""
