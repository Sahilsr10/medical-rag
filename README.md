# 🏥 Medical Research RAG

A Retrieval-Augmented Generation (RAG) application for biomedical research papers. Upload research PDFs, ask domain questions, and receive citation-grounded answers with page references and retrieval confidence scores.

Live Demo: https://medical-rag-gpcr4bym7xr9btaorz69rz.streamlit.app/

---

## Features

- **Drag-and-drop PDF ingestion** — parses pages and extracts metadata (authors, title, publication year, page numbers) via PyMuPDF (`fitz`).
- **Biomedical embeddings** — `NeuML/pubmedbert-base-embeddings` (768-dim, trained on 33M PubMed abstracts).
- **Per-session FAISS cosine retrieval** — each browser session stores its own isolated `IndexFlatIP` vector store under `./data/vector_store/<session_id>`, preventing cross-user data leakage while supporting single-paper removal and full reset.
- **Citation-enforced Q&A** — Groq (`llama-3.1-8b-instant`) answers strictly from retrieved excerpts with inline `[Authors, Year]` citations and page-level source cards.
- **Safe UI rendering** — HTML-escapes paper metadata and LLM outputs before rendering structured markdown lists.
- **Adjustable retrieval controls** — `top-k` chunk count and `Minimum similarity` cutoff sliders.

---

## Project Structure

```text
medical-rag/
├── app.py                          # Streamlit UI (session-isolated FAISS + Q&A)
├── rag_pipeline.py                 # Core PDF ingestion, PubMedBERT, FAISS store & RAG pipeline
├── ui_helpers.py                   # Safe secrets/env loading, HTML escaping, markdown rendering
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Container build (Python 3.11 + Streamlit on port 8501)
├── .dockerignore
├── .env.example                    # Local environment template
├── .gitignore
├── .github/
│   └── workflows/
│       └── ci.yml                  # flake8 lint, unit tests, and Docker build
├── .streamlit/
│   ├── config.toml                 # Streamlit server & dark theme settings
│   └── secrets.toml.example        # Streamlit Cloud secrets template
└── tests/                          # Unit tests (unittest / pytest compatible)
```

---

## Quick Start (Local)

### 1. Clone & install

```bash
git clone https://github.com/Sahilsr10/medical-rag.git
cd medical-rag
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your API key

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY (free key at https://console.groq.com)
```

*(For Streamlit Cloud, copy `.streamlit/secrets.toml.example` structure into App Settings → Secrets.)*

### 3. Run

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Docker

```bash
docker build -t medical-rag .
docker run -p 8501:8501 -e GROQ_API_KEY=gsk_your_key_here medical-rag
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Retrieval Settings

| Setting | Meaning |
|---|---|
| **Chunks to retrieve (`top-k`)** | Maximum number of chunks fetched from FAISS before similarity filtering |
| **Minimum similarity (`0.45`)** | Cosine similarity cutoff (`0.10`–`0.90`). **Higher** = stricter, higher-precision matches; **Lower** = broader recall |

Recommended ranges:
- `0.60+` — strict, high precision
- `0.45` — balanced default
- `0.30` — lenient, high recall
