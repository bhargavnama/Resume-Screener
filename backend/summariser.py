"""Resume summarisation — LangChain map-reduce with rule-based fallback."""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from backend.schemas import SummariseResponse

# ── Skill keyword catalogue (50+ terms) ─────────────────────────────────────

SKILL_KEYWORDS: List[str] = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "Rust",
    "Ruby", "PHP", "Swift", "Kotlin", "Scala", "R", "MATLAB",
    "SQL", "NoSQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch",
    "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "Ansible",
    "CI/CD", "Jenkins", "GitHub Actions", "GitLab CI",
    "React", "Angular", "Vue", "Next.js", "Node.js", "Express", "Django", "Flask", "FastAPI",
    "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy", "Spark", "Hadoop",
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "REST", "GraphQL", "gRPC", "Microservices",
    "Linux", "Git", "Agile", "Scrum", "JIRA",
    "Tableau", "Power BI", "Excel",
    "HTML", "CSS", "Sass", "Tailwind",
    "Figma", "Sketch",
    "Product Management", "A/B Testing", "Data Analysis",
    "Communication", "Leadership", "Problem Solving",
]

# ── Degree patterns ─────────────────────────────────────────────────────────

DEGREE_PATTERNS: List[str] = [
    r"B\.?Tech",
    r"B\.?S\.?c?",
    r"B\.?E\.?",
    r"B\.?A\.?",
    r"M\.?Tech",
    r"M\.?S\.?c?",
    r"M\.?E\.?",
    r"M\.?A\.?",
    r"M\.?B\.?A\.?",
    r"Ph\.?D\.?",
    r"Bachelor(?:'s)?",
    r"Master(?:'s)?",
    r"Doctorate",
    r"Associate(?:'s)?",
]

# ── Experience-year patterns ─────────────────────────────────────────────────

EXPERIENCE_PATTERN: re.Pattern[str] = re.compile(
    r"(\d{1,2})\+?\s*(?:years?|yrs?)\b", re.IGNORECASE
)

# ── Name heuristic ───────────────────────────────────────────────────────────

NAME_PATTERN: re.Pattern[str] = re.compile(
    r"^([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,3})\s*$", re.MULTILINE
)


# ═══════════════════════════════════════════════════════════════════════════
# Rule-based fallback summariser
# ═══════════════════════════════════════════════════════════════════════════

def _extract_skills(text: str) -> List[str]:
    """Match skills from the keyword catalogue (case-insensitive)."""
    found: List[str] = []
    text_lower: str = text.lower()
    for skill in SKILL_KEYWORDS:
        # Word-boundary match to avoid partial hits
        pattern = re.compile(r"\b" + re.escape(skill) + r"\b", re.IGNORECASE)
        if pattern.search(text):
            found.append(skill)
    return sorted(set(found))


def _extract_education(text: str) -> List[str]:
    """Find degree mentions and surrounding context."""
    results: List[str] = []
    for pattern in DEGREE_PATTERNS:
        matches = re.finditer(
            r"(?:^|[•\-–—\n])\s*.*?" + pattern + r".*",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
        for m in matches:
            line: str = m.group().strip().lstrip("•-–— \t")
            if line and line not in results:
                results.append(line)
    return results[:5]  # cap at 5 entries


def _extract_experience_years(text: str) -> Optional[int]:
    """Find the largest 'X years' mention."""
    matches: List[str] = EXPERIENCE_PATTERN.findall(text)
    if not matches:
        return None
    return max(int(y) for y in matches)


def _extract_name(text: str) -> Optional[str]:
    """Heuristic: first line matching 'Firstname Lastname'."""
    m = NAME_PATTERN.search(text[:500])  # look in first ~500 chars
    return m.group(1).strip() if m else None


def _build_summary(text: str, skills: List[str], education: List[str],
                    experience_years: Optional[int]) -> str:
    """Produce a short narrative summary from extracted fields."""
    parts: List[str] = []
    if experience_years is not None:
        parts.append(f"Approximately {experience_years} years of experience.")
    if skills:
        top = skills[:10]
        parts.append(f"Key skills: {', '.join(top)}.")
    if education:
        parts.append(f"Education: {'; '.join(education[:3])}.")
    if not parts:
        # Fall back to first 300 chars of resume
        parts.append(text[:300].strip() + "…")
    return " ".join(parts)


def rule_based_summarise(resume_text: str, candidate_id: str) -> SummariseResponse:
    """Summarise a resume using regex-based extraction (no LLM required).

    Args:
        resume_text: Full text of the resume.
        candidate_id: Identifier for the candidate.

    Returns:
        A ``SummariseResponse`` with extracted fields.
    """
    name: Optional[str] = _extract_name(resume_text)
    skills: List[str] = _extract_skills(resume_text)
    education: List[str] = _extract_education(resume_text)
    experience_years: Optional[int] = _extract_experience_years(resume_text)
    summary: str = _build_summary(resume_text, skills, education, experience_years)

    return SummariseResponse(
        candidate_id=candidate_id,
        name=name,
        skills=skills,
        experience_years=experience_years,
        education=education,
        summary=summary,
    )


# ═══════════════════════════════════════════════════════════════════════════
# LangChain map-reduce summariser
# ═══════════════════════════════════════════════════════════════════════════

def _langchain_available() -> bool:
    """Return True if OPENAI_API_KEY is configured."""
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def langchain_summarise(resume_text: str, candidate_id: str) -> SummariseResponse:
    """Summarise a resume using LangChain map-reduce chain with OpenAI.

    Falls back to rule-based extraction if JSON parsing of LLM output fails.

    Args:
        resume_text: Full text of the resume.
        candidate_id: Identifier for the candidate.

    Returns:
        A ``SummariseResponse`` with extracted or generated fields.
    """
    from langchain.chains.summarize import load_summarize_chain
    from langchain.prompts import PromptTemplate
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.docstore.document import Document
    from langchain_openai import ChatOpenAI

    # Split resume into manageable chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks: List[str] = splitter.split_text(resume_text)
    docs: List[Document] = [Document(page_content=c) for c in chunks]

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    map_prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "Extract the following information from this resume section:\n"
            "- Skills (technical and soft)\n"
            "- Work experience (company, role, years)\n"
            "- Education (degree, institution)\n"
            "- Candidate name if visible\n\n"
            "Resume section:\n{text}\n\n"
            "Provide the extracted information in a structured format."
        ),
    )

    combine_prompt = PromptTemplate(
        input_variables=["text"],
        template=(
            "You are given extracted information from multiple sections of a resume. "
            "Combine them into a single structured JSON profile with these exact keys:\n"
            '{{"name": "string or null", "skills": ["list of skills"], '
            '"experience_years": integer_or_null, '
            '"education": ["list of degree descriptions"], '
            '"summary": "2-3 sentence professional summary"}}\n\n'
            "Extracted sections:\n{text}\n\n"
            "Return ONLY the JSON object, no other text."
        ),
    )

    chain = load_summarize_chain(
        llm,
        chain_type="map_reduce",
        map_prompt=map_prompt,
        combine_prompt=combine_prompt,
    )

    result = chain.invoke(docs)
    output_text: str = result.get("output_text", "")

    # Try to parse LLM output as JSON
    try:
        # Find JSON object in response
        json_match = re.search(r"\{.*\}", output_text, re.DOTALL)
        if json_match:
            parsed: Dict = json.loads(json_match.group())
            return SummariseResponse(
                candidate_id=candidate_id,
                name=parsed.get("name"),
                skills=parsed.get("skills", []),
                experience_years=parsed.get("experience_years"),
                education=parsed.get("education", []),
                summary=parsed.get("summary", ""),
            )
    except (json.JSONDecodeError, KeyError):
        pass

    # If JSON parsing fails, fall back to rule-based + LLM summary text
    fallback: SummariseResponse = rule_based_summarise(resume_text, candidate_id)
    if output_text.strip():
        fallback.summary = output_text.strip()[:500]
    return fallback


def summarise(resume_text: str, candidate_id: str) -> SummariseResponse:
    """Summarise a resume — uses LangChain if OPENAI_API_KEY is set, else rule-based.

    Args:
        resume_text: Full text of the resume.
        candidate_id: Identifier for the candidate.

    Returns:
        A ``SummariseResponse`` with structured profile data.
    """
    if _langchain_available():
        return langchain_summarise(resume_text, candidate_id)
    return rule_based_summarise(resume_text, candidate_id)
