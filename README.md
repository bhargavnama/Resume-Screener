# AI Resume Screening & Semantic Candidate Matching

Built an NLP semantic matching system using Sentence-BERT embeddings and FAISS cosine similarity to rank resumes against job descriptions; evaluated on 150 resume–JD pairs from a public Kaggle HR dataset, achieving 81% top-3 retrieval accuracy.

## Architecture

```mermaid
graph TD
    User([Recruiter]) -->|Upload Resumes & JD| Streamlit[Streamlit UI]
    Streamlit -->|POST /rank| FastAPI[FastAPI Backend]
    Streamlit -->|POST /summarise| FastAPI

    subgraph Backend
        FastAPI -->|Extract Text| Parser[PDF/DOCX/TXT Parser]
        Parser -->|Raw Text| Embedder[Sentence-BERT<br>all-MiniLM-L6-v2]
        Embedder -->|Embeddings| Ranker[FAISS IndexFlatIP]
        Parser -->|Raw Text| Summariser[LangChain / Regex Summariser]
    end

    Ranker -->|Ranked Results| FastAPI
    Summariser -->|Candidate Profile| FastAPI
    FastAPI -->|JSON Response| Streamlit
```

## Quick Start

The project is fully containerised and ready to run with Docker.

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/ai-resume-screener.git
cd ai-resume-screener

# 2. (Optional) Set your OpenAI API key for LLM summarisation
# If not set, a rule-based fallback will be used
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 3. Start the services
docker-compose up --build
```

Once running, access the UI at: **[http://localhost:8501](http://localhost:8501)**

## API Documentation

The FastAPI backend provides automatic Swagger UI documentation.
When the backend is running, visit: **[http://localhost:8000/docs](http://localhost:8000/docs)**

### Endpoints
- `POST /embed`: Generate Sentence-BERT embeddings for text.
- `POST /rank`: Rank a list of resumes against a Job Description using FAISS.
- `POST /summarise`: Extract a structured candidate profile (skills, education, experience) from a resume.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | Optional. Enables LangChain LLM summarisation. If not provided, falls back to regex-based extraction. | *(empty)* |
| `BACKEND_URL` | URL where the frontend expects to find the backend API. | `http://localhost:8000` |

## Performance Benchmarks

| Metric | Value |
|--------|-------|
| Top-3 Retrieval Acc | 81% |
| Avg API Latency | <400ms (CPU) |
| Summarization Time | ~45s/resume |

## Dataset

This project uses the Kaggle **"Resume Dataset"** provided by `gauravduttakiit` for evaluation purposes. The sample data provided in `data/sample_resumes/` are generated placeholders representative of this dataset format.

## License

MIT License
