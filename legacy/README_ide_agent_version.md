# 🎓 DUK AI Tutor — Enterprise Hybrid RAG System

An enterprise-grade **Retrieval-Augmented Generation (RAG)** assistant and academic tutor built for **Digital University Kerala (DUK)**. Powered by **ChromaDB**, **BM25**, **Cross-Encoder Re-Ranking**, and local **Ollama (`llama3.2`)**, it pairs factual curriculum grounding with conversational teaching.

---

## 🌟 Key Features

- **Two-Stage Hybrid Retrieval with RRF:**
  - **Dense Semantic Retrieval:** ChromaDB with `all-MiniLM-L6-v2` embeddings.
  - **Sparse Lexical Retrieval:** `BM25Okapi` inverted index for exact course codes, acronyms, and credit patterns.
  - **Reciprocal Rank Fusion (RRF):** Mathematical rank fusion ($k=60$) balancing dense and lexical candidates.
  - **Deep Cross-Encoder Re-Ranking:** `ms-marco-MiniLM-L-6-v2` performing all-to-all token attention on candidate pairs.
- **Pedagogical AI Tutor Persona:**
  - Understands curriculum boundaries from syllabus context while actively teaching academic topics (code samples, analogies, explanations) via parametric LLM intelligence.
- **Multi-Modal Interfaces:**
  - **Terminal CLI:** Rich interactive terminal interface with source citations.
  - **FastAPI Backend & Sleek Web UI:** Glassmorphic UI with real-time token streaming via Server-Sent Events (SSE).
- **Automated LLM-as-a-Judge Evaluation (`evaluate.py`):**
  - Benchmarks Faithfulness (1–5) and Answer Relevance (1–5) with deterministic scoring.
- **Production Dockerization:**
  - Multi-container `docker-compose` setup separating Ollama inference from the application runtime with non-root security and persistent volumes.

---

## 🏗️ Architecture

```
                       Host / Browser
                             │
                             ▼ (HTTP / SSE :8000)
              ┌───────────────────────────────┐
              │  duk-rag-app (FastAPI + Web)  │
              └──────────────┬────────────────┘
                             │
            ┌────────────────┴────────────────┐
            ▼                                 ▼
   ┌─────────────────┐               ┌─────────────────┐
   │ Dense Retrieval │               │ Sparse Search   │
   │ ChromaDB Vector │               │ BM25Okapi Index │
   └────────┬────────┘               └────────┬────────┘
            │                                 │
            └────────► Reciprocal Rank ◄──────┘
                       Fusion (RRF)
                            │
                            ▼
               Cross-Encoder Re-Ranker
             (ms-marco-MiniLM-L-6-v2)
                            │
                            ▼
              Top-K Context + Tutor Persona
                            │
                            ▼ (Internal HTTP :11434)
              ┌───────────────────────────────┐
              │   duk-ollama (llama3.2 LLM)   │
              └───────────────────────────────┘
```

---

## 🚀 Quickstart: Running Locally

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai) installed with `llama3.2:latest`:
  ```bash
  ollama pull llama3.2:latest
  ollama serve
  ```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Ingest Syllabus Data (if not already built)
```bash
python ingest.py
```

### 4. Launch Options

#### Option A: Interactive Terminal CLI
```bash
python chatbot.py
```

#### Option B: Modern Web UI & FastAPI Server
```bash
python app.py
```
Open your browser at: **`http://localhost:8000`**

#### Option C: Run Automated Evaluations
```bash
python evaluate.py
```

---

## 🐳 Running with Docker (Recommended for Production)

Deploy the entire stack (Ollama + FastAPI + Web UI + Volumes) with a single command:

```bash
docker compose up --build
```

- **Web UI:** Access at `http://localhost:8000`
- **Ollama API:** Accessible at `http://localhost:11434`
- **Data Persistence:**
  - Vector database and BM25 index are mounted from `./data`.
  - Ollama model weights persist in the named volume `duk_ollama_models`.

To stop the containers:
```bash
docker compose down
```

---

## 📡 REST API Reference

### Health Check
```bash
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "ready": true,
  "knowledge_chunks": 420,
  "ollama_connected": true,
  "ollama_model": "llama3.2:latest"
}
```

### Chat Completion (JSON)
```bash
POST /api/chat
Content-Type: application/json

{
  "query": "What are the outcomes of Web Engineering?",
  "stream": false
}
```

### Real-Time Streaming (SSE)
```bash
POST /api/chat
Content-Type: application/json

{
  "query": "Teach me Flexbox and Grid from the Web Engineering syllabus",
  "stream": true
}
```
*Streams Server-Sent Events with `event: sources`, `event: token`, and `event: done`.*

---

## 📁 Repository Structure

```
DUK_chatbot/
├── app.py                   # Production FastAPI server & embedded Web UI
├── chatbot.py               # Hybrid RAG engine (Chroma + BM25 + RRF + Cross-Encoder)
├── ingest.py                # PyMuPDF parser, chunker, & vector/BM25 builder
├── evaluate.py              # Automated LLM-as-a-judge evaluation harness
├── main.py                  # Resilient web crawler for duk.ac.in
├── requirements.txt         # Project dependencies
├── Dockerfile               # Multi-stage, slim, pre-cached container image
├── docker-compose.yml       # Production multi-container orchestration
├── .dockerignore            # Build context exclusions
├── .env.example             # Documented configuration variables
├── conversation_history.md  # Workspace audit log & technical discussions
└── data/
    ├── vectordb/            # ChromaDB persistent collections
    ├── bm25_index.pkl       # Serialized BM25 lexical index
    └── pdfs/                # Crawled curriculum syllabus PDFs
```

---

## 📜 License & Acknowledgements
Developed for **Digital University Kerala (DUK)** academic community. Built with open-source models from Meta (Llama), sentence-transformers, and ChromaDB.
