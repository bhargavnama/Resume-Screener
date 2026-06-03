"""FastAPI application — AI Resume Screening & Semantic Candidate Matching."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator, List

from fastapi import FastAPI, HTTPException

from backend.embedder import SentenceBERTEmbedder
from backend.ranker import FAISSRanker
from backend.schemas import (
    EmbedRequest,
    EmbedResponse,
    RankRequest,
    RankResult,
    SummariseRequest,
    SummariseResponse,
)
from backend.summariser import summarise

logger = logging.getLogger(__name__)

# ── Lifespan — warm up the embedding model at startup ────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Pre-load the SentenceBERT model so the first request is fast."""
    logger.info("Loading SentenceBERT model …")
    SentenceBERTEmbedder()  # triggers singleton initialisation
    logger.info("Model loaded and ready.")
    yield


app = FastAPI(
    title="AI Resume Screener",
    description=(
        "NLP-powered resume screening API using Sentence-BERT embeddings "
        "and FAISS cosine-similarity ranking."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── POST /embed ──────────────────────────────────────────────────────────

@app.post("/embed", response_model=EmbedResponse)
async def embed_text(request: EmbedRequest) -> EmbedResponse:
    """Embed a text string using SentenceBERT.

    Returns a 384-dimensional L2-normalised vector and an approximate token count.
    """
    try:
        embedder = SentenceBERTEmbedder()
        embedding = embedder.embed(request.text)
        token_count: int = len(request.text.split())
        return EmbedResponse(
            embedding=embedding.tolist(),
            token_count=token_count,
        )
    except Exception as exc:
        logger.exception("Error in /embed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── POST /rank ───────────────────────────────────────────────────────────

@app.post("/rank", response_model=List[RankResult])
async def rank_resumes(request: RankRequest) -> List[RankResult]:
    """Rank resumes against a job description using FAISS cosine similarity."""
    try:
        embedder = SentenceBERTEmbedder()
        ranker = FAISSRanker()

        # Embed JD
        jd_embedding = embedder.embed(request.jd_text)

        # Embed all resumes in a single batch
        resume_texts: List[str] = [r.text for r in request.resumes]
        resume_ids: List[str] = [r.id for r in request.resumes]
        resume_embeddings = embedder.embed_batch(resume_texts)

        # Rank
        results = ranker.rank(
            jd_embedding=jd_embedding,
            resume_embeddings=resume_embeddings,
            resume_ids=resume_ids,
            top_k=request.top_k,
        )

        return [RankResult(**r) for r in results]
    except Exception as exc:
        logger.exception("Error in /rank")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── POST /summarise ──────────────────────────────────────────────────────

@app.post("/summarise", response_model=SummariseResponse)
async def summarise_resume(request: SummariseRequest) -> SummariseResponse:
    """Generate a structured candidate profile from resume text.

    Uses LangChain map-reduce summarisation when OPENAI_API_KEY is set;
    otherwise falls back to a rule-based regex extractor.
    """
    try:
        return summarise(
            resume_text=request.resume_text,
            candidate_id=request.candidate_id,
        )
    except Exception as exc:
        logger.exception("Error in /summarise")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
