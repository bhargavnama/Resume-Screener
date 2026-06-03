"""Streamlit recruiter UI for AI Resume Screening & Semantic Candidate Matching."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:8000")

# ── Page Configuration ───────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .score-bar {
        height: 20px;
        border-radius: 10px;
        background: linear-gradient(90deg, #e0e0e0 0%, #e0e0e0 100%);
        overflow: hidden;
        margin: 4px 0;
    }
    .score-bar-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    .score-green { background: linear-gradient(90deg, #00c853, #69f0ae); }
    .score-yellow { background: linear-gradient(90deg, #ffd600, #ffff00); }
    .score-red { background: linear-gradient(90deg, #ff1744, #ff8a80); }
    .skill-tag {
        display: inline-block;
        padding: 4px 12px;
        margin: 3px;
        border-radius: 16px;
        background-color: #e3f2fd;
        color: #1565c0;
        font-size: 0.85em;
        font-weight: 500;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #e0e0e0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar Navigation ──────────────────────────────────────────────────

st.sidebar.title("📄 AI Resume Screener")
st.sidebar.markdown("---")
page: str = st.sidebar.radio(
    "Navigate to:",
    ["🏆 Resume Ranker", "👤 Candidate Profile"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Backend:** `{}`".format(BACKEND_URL),
)
st.sidebar.markdown(
    "Built with Sentence-BERT & FAISS  \n"
    "[API Docs]({}/docs)".format(BACKEND_URL)
)


# ── Helper Functions ─────────────────────────────────────────────────────

def _score_color_class(score: float) -> str:
    """Return CSS class based on score threshold."""
    if score >= 0.70:
        return "score-green"
    elif score >= 0.50:
        return "score-yellow"
    return "score-red"


def _score_color_hex(score: float) -> str:
    """Return hex colour based on score threshold."""
    if score >= 0.70:
        return "#00c853"
    elif score >= 0.50:
        return "#ffd600"
    return "#ff1744"


def _render_score_bar(score: float) -> str:
    """Return HTML for a coloured score bar."""
    pct: float = score * 100
    css_class: str = _score_color_class(score)
    return (
        f'<div class="score-bar">'
        f'<div class="score-bar-fill {css_class}" style="width: {pct:.1f}%;"></div>'
        f"</div>"
    )


def _read_file_bytes(uploaded_file: Any) -> bytes:
    """Read uploaded file bytes."""
    return uploaded_file.read()


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1 — Resume Ranker
# ═══════════════════════════════════════════════════════════════════════════

if page == "🏆 Resume Ranker":
    st.title("🏆 Resume Ranker")
    st.markdown(
        "Paste a **Job Description** and upload resumes to rank candidates "
        "by semantic similarity."
    )
    st.markdown("---")

    # ── Input section ────────────────────────────────────────────────
    col_jd, col_upload = st.columns([1, 1])

    with col_jd:
        st.subheader("📝 Job Description")
        jd_text: str = st.text_area(
            "Paste the job description here:",
            height=250,
            placeholder="e.g. We are looking for a Senior Python Developer with experience in ML...",
        )

    with col_upload:
        st.subheader("📎 Upload Resumes")
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, or TXT files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            st.info(f"📁 {len(uploaded_files)} file(s) uploaded")

    st.markdown("---")

    # ── Top-K slider ─────────────────────────────────────────────────
    top_k: int = st.slider("Number of top candidates to show:", 1, 20, 5)

    # ── Rank button ──────────────────────────────────────────────────
    if st.button("🚀 Rank Candidates", type="primary", use_container_width=True):
        if not jd_text.strip():
            st.error("⚠️ Please enter a Job Description.")
        elif not uploaded_files:
            st.error("⚠️ Please upload at least one resume.")
        else:
            with st.spinner("Parsing resumes and computing rankings…"):
                # Parse uploaded files by sending raw text
                resumes: List[Dict[str, str]] = []
                parse_errors: List[str] = []

                for f in uploaded_files:
                    file_bytes: bytes = f.read()
                    filename: str = f.name

                    # Determine file type and extract text locally for simplicity
                    ext: str = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
                    text: Optional[str] = None

                    if ext == "txt":
                        try:
                            text = file_bytes.decode("utf-8")
                        except UnicodeDecodeError:
                            text = file_bytes.decode("latin-1")
                    elif ext == "pdf":
                        try:
                            import fitz
                            with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
                                text = "\n".join(
                                    page.get_text() for page in pdf
                                )
                        except Exception as e:
                            parse_errors.append(f"{filename}: {e}")
                    elif ext == "docx":
                        try:
                            import io
                            import docx
                            doc = docx.Document(io.BytesIO(file_bytes))
                            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
                        except Exception as e:
                            parse_errors.append(f"{filename}: {e}")
                    else:
                        parse_errors.append(f"{filename}: unsupported format")

                    if text and text.strip():
                        resumes.append({"id": filename, "text": text.strip()})

                if parse_errors:
                    for err in parse_errors:
                        st.warning(f"⚠️ Could not parse: {err}")

                if not resumes:
                    st.error("❌ No resumes could be parsed. Please check your files.")
                else:
                    # Call /rank endpoint
                    try:
                        response = requests.post(
                            f"{BACKEND_URL}/rank",
                            json={
                                "jd_text": jd_text,
                                "resumes": resumes,
                                "top_k": top_k,
                            },
                            timeout=120,
                        )
                        response.raise_for_status()
                        results: List[Dict] = response.json()

                        st.success(f"✅ Ranked {len(results)} candidates!")
                        st.markdown("### 📊 Results")

                        # Results table
                        for r in results:
                            score: float = r["score"]
                            pct: float = score * 100
                            color: str = _score_color_hex(score)

                            col1, col2, col3 = st.columns([1, 3, 2])
                            with col1:
                                st.markdown(f"### #{r['rank']}")
                            with col2:
                                st.markdown(f"**{r['id']}**")
                                st.markdown(
                                    _render_score_bar(score),
                                    unsafe_allow_html=True,
                                )
                            with col3:
                                st.markdown(
                                    f"<span style='font-size:1.5em; font-weight:bold; color:{color};'>"
                                    f"{pct:.1f}%</span>",
                                    unsafe_allow_html=True,
                                )
                            st.markdown("---")

                    except requests.exceptions.ConnectionError:
                        st.error(
                            f"❌ Cannot connect to backend at `{BACKEND_URL}`. "
                            "Is the server running?"
                        )
                    except requests.exceptions.HTTPError as e:
                        st.error(f"❌ Backend error: {e.response.text}")
                    except Exception as e:
                        st.error(f"❌ Unexpected error: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2 — Candidate Profile
# ═══════════════════════════════════════════════════════════════════════════

elif page == "👤 Candidate Profile":
    st.title("👤 Candidate Profile Generator")
    st.markdown(
        "Upload a single resume to generate a **structured candidate profile** "
        "using AI-powered extraction."
    )
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload a resume (PDF, DOCX, or TXT)",
        type=["pdf", "docx", "txt"],
        key="profile_upload",
    )

    if uploaded_file is not None:
        st.info(f"📁 File: **{uploaded_file.name}**")

    if st.button("🔍 Generate Profile", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.error("⚠️ Please upload a resume file.")
        else:
            with st.spinner("Extracting candidate profile…"):
                file_bytes: bytes = uploaded_file.read()
                filename: str = uploaded_file.name

                # Parse text
                ext: str = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
                text: Optional[str] = None

                if ext == "txt":
                    try:
                        text = file_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        text = file_bytes.decode("latin-1")
                elif ext == "pdf":
                    try:
                        import fitz
                        with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
                            text = "\n".join(page.get_text() for page in pdf)
                    except Exception as e:
                        st.error(f"❌ Could not parse PDF: {e}")
                elif ext == "docx":
                    try:
                        import io
                        import docx
                        doc = docx.Document(io.BytesIO(file_bytes))
                        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
                    except Exception as e:
                        st.error(f"❌ Could not parse DOCX: {e}")
                else:
                    st.error(f"❌ Unsupported file format: .{ext}")

                if text and text.strip():
                    try:
                        candidate_id: str = filename.rsplit(".", 1)[0]
                        response = requests.post(
                            f"{BACKEND_URL}/summarise",
                            json={
                                "resume_text": text.strip(),
                                "candidate_id": candidate_id,
                            },
                            timeout=120,
                        )
                        response.raise_for_status()
                        profile: Dict = response.json()

                        st.success("✅ Profile generated!")
                        st.markdown("---")

                        # ── Display Profile ──────────────────────────
                        col_left, col_right = st.columns([1, 1])

                        with col_left:
                            st.markdown("### 🧑 Candidate Info")
                            st.markdown(
                                f"**Name:** {profile.get('name') or 'Not detected'}"
                            )
                            st.markdown(
                                f"**Candidate ID:** `{profile['candidate_id']}`"
                            )

                            exp = profile.get("experience_years")
                            if exp is not None:
                                st.markdown(f"**Experience:** {exp} years")
                            else:
                                st.markdown("**Experience:** Not detected")

                        with col_right:
                            st.markdown("### 🎓 Education")
                            education: List[str] = profile.get("education", [])
                            if education:
                                for edu in education:
                                    st.markdown(f"- {edu}")
                            else:
                                st.markdown("_No education information detected._")

                        st.markdown("---")

                        # ── Skills as Tags ────────────────────────────
                        st.markdown("### 🛠️ Skills")
                        skills: List[str] = profile.get("skills", [])
                        if skills:
                            tags_html: str = " ".join(
                                f'<span class="skill-tag">{s}</span>' for s in skills
                            )
                            st.markdown(tags_html, unsafe_allow_html=True)
                        else:
                            st.markdown("_No skills detected._")

                        st.markdown("---")

                        # ── Summary ────────────────────────────────────
                        st.markdown("### 📝 Summary")
                        st.markdown(profile.get("summary", "_No summary available._"))

                        st.markdown("---")

                        # ── Download JSON ─────────────────────────────
                        json_str: str = json.dumps(profile, indent=2)
                        st.download_button(
                            label="⬇️ Download as JSON",
                            data=json_str,
                            file_name=f"{candidate_id}_profile.json",
                            mime="application/json",
                            use_container_width=True,
                        )

                    except requests.exceptions.ConnectionError:
                        st.error(
                            f"❌ Cannot connect to backend at `{BACKEND_URL}`. "
                            "Is the server running?"
                        )
                    except requests.exceptions.HTTPError as e:
                        st.error(f"❌ Backend error: {e.response.text}")
                    except Exception as e:
                        st.error(f"❌ Unexpected error: {e}")
