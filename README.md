# 🎓 DUK AI Tutor — Hybrid RAG + Fine-tuning + Docker

An AI tutor for **Digital University Kerala** students. It knows exactly what is in
every DUK syllabus (courses, codes, credits, outcomes, modules, references) and it
can *teach* those topics like a personal tutor.

Under the hood it is a **Retrieval-Augmented Generation (RAG)** system:

```
 Student question
      │
      ▼
 ① Condense follow-up ("which course is it for?" → standalone query)   [LLM]
      │
      ▼
 ② Hybrid retrieval ──► Dense (BGE embeddings + ChromaDB)  ─┐
                    └─► Sparse (BM25 keywords)            ─┴─► RRF fusion ─► Cross-encoder rerank ─► top 6 chunks
      │
      ▼
 ③ Grounded prompt: rules + numbered sources [S1..S6] + chat history + question
      │
      ▼
 ④ LLM (Llama 3.2 via Ollama, optionally QLoRA fine-tuned) streams the answer with citations
```

Everything runs **locally**: no API keys and no data leaves your machine.

---

## 📚 Learn the project (read in this order)

| # | Chapter | You will learn |
|---|---|---|
| **00** | **[How it works — question → answer](docs/00-how-it-works.md)** | **Start here: one real question through every layer, the peculiarities, the metrics** |
| 01 | [Architecture](docs/01-architecture.md) | The big picture, every file's job, how a request flows |
| 02 | [Data pipeline](docs/02-data-pipeline.md) | Crawling, PDF extraction, cleaning, **deduplication**, **course-aware chunking** |
| 03 | [Retrieval](docs/03-retrieval.md) | Embeddings, cosine similarity, vector DBs, BM25, RRF, cross-encoders |
| 04 | [Generation & prompting](docs/04-generation-and-prompting.md) | How LLMs work, Ollama, prompts, grounding, citations, query rewriting, streaming |
| 05 | [Evaluation](docs/05-evaluation.md) | Hit@k, MRR, ablations, LLM-as-a-judge and its traps, latency |
| 06 | [Fine-tuning](docs/06-fine-tuning.md) | Synthetic data, contrastive embedder training, **LoRA / QLoRA**, RAFT, exporting to Ollama |
| 07 | [API & web UI](docs/07-api-and-ui.md) | FastAPI, Pydantic, Server-Sent Events, XSS safety |
| 08 | [Docker](docs/08-docker.md) | Images, layers, multi-stage builds, compose, volumes, GPUs |
| 09 | [Python concepts](docs/09-python-concepts.md) | Packages, dataclasses, generators, type hints, context managers, testing with fakes |
| 10 | [Glossary & interview prep](docs/10-glossary-and-interview.md) | Every term in one place + questions you will be asked |
| 11 | [Testing](docs/11-testing.md) | How to test each layer and how test cases are defined |
| 12 | [Deployment & readiness](docs/12-deployment.md) | Release gates, the readiness dashboard, deploying to Hugging Face Spaces |
| 13 | [Oracle Cloud free hosting](docs/13-oracle-free-tier.md) | Step by step: a public server with Ollama, HTTPS, rate limiting |

The original code is kept in [`legacy/`](legacy/) so you can compare *before* and *after*.

---

## 🚀 Quickstart (local)

**One command (Windows):** double-click `start.bat`, or run `.\start.ps1`. It starts
Ollama if it isn't running, downloads the model if missing, loads it into memory,
checks the index and opens the web UI. Settings live in `.env` (created from
`.env.example` on first run). Options: `-Port 9000`, `-NoBrowser`, `-Cli`. On Ctrl+C
it stops the Ollama server it started (an Ollama that was already running is left alone).

Manual steps:

```bash
# 1. Install (PyTorch first — CPU build is fine for the app)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Get the LLM
ollama pull llama3.2:latest

# 3. (optional) re-crawl the PDFs — they are already in data/pdfs
python crawl.py

# 4. Build the indexes (≈5–8 min on CPU; add --resume if it gets interrupted)
python ingest.py

# 5a. Chat in the terminal
python chatbot.py

# 5b. ...or in the browser → http://localhost:8000
uvicorn app:app --port 8000

# 6. Measure quality
python evaluate.py              # retrieval metrics (fast)
python evaluate.py --generate   # + answer quality with an LLM judge (slow)
python -m evals.dashboard        # deploy-readiness charts → evals/figures/

# 7. Unit tests
pip install -r requirements-dev.txt
pytest
```

## 🐳 Quickstart (Docker)

```bash
docker compose up -d ollama ollama-init                    # LLM server + model download
docker compose run --rm app python -m duk_tutor.ingest     # build indexes into ./data
docker compose up -d app                                   # → http://localhost:8000
```

Public server for free: see [docs/13-oracle-free-tier.md](docs/13-oracle-free-tier.md) (`deploy/oracle/`).

Low on RAM (this laptop has 7.4 GB)? Keep Ollama on the host and run only the app container.
See [docs/08-docker.md](docs/08-docker.md#running-on-a-low-ram-laptop).

## 🔧 Fine-tuning (summary)

```bash
pip install -r requirements-finetune.txt
python -m finetune.generate_dataset            # synthetic Q&A from our chunks
python -m finetune.train_embedder              # better retrieval (CPU OK)
python -m finetune.train_llm_qlora             # better answers (needs CUDA GPU / Colab)
python -m finetune.export_to_ollama            # → Ollama model "duk-tutor"
```
Full walkthrough: [docs/06-fine-tuning.md](docs/06-fine-tuning.md).

---

## 🗂️ Project layout

```
duk_tutor/              the application package
  config.py             all settings (env vars DUK_*)
  pdf_processing.py     extract → clean → course sections → chunks; BM25 tokenizer
  ingest.py             build ChromaDB + BM25 indexes (deduplicated, resumable)
  retriever.py          hybrid search: dense + BM25 → RRF → cross-encoder
  llm.py                Ollama client wrapper (chat, streaming)
  tutor.py              one RAG turn: condense → retrieve → prompt → stream
  api.py                FastAPI server (JSON + SSE streaming)
  cli.py                rich terminal chat
  static/index.html     web chat UI
evals/                  evaluation harness + golden question set + reports
finetune/               dataset generation, embedder training, QLoRA, Ollama export
tests/                  fast unit tests (no models needed)
docs/                   the learning material
legacy/                 the original v1 code, for comparison
crawl.py                DUK website crawler (downloads syllabus PDFs)
chatbot.py, ingest.py, evaluate.py, app.py   short entry points
Dockerfile, docker-compose*.yml               containerisation
```

## ⚙️ Configuration

Every value in [duk_tutor/config.py](duk_tutor/config.py) can be overridden with an
environment variable or a `.env` file (copy [.env.example](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `DUK_LLM_MODEL` | `llama3.2:latest` | Ollama model (use `duk-tutor` after fine-tuning) |
| `DUK_OLLAMA_HOST` | `http://localhost:11434` | where Ollama runs |
| `DUK_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | embedder (use `models/duk-embedder` after fine-tuning; **re-ingest after changing**) |
| `DUK_TOP_K` | `6` | chunks put into the prompt |
| `DUK_EMBED_BATCH_SIZE` | `8` | lower = less RAM during ingestion |

## 🆚 What changed from v1

| Problem in v1 | Fix in v2 |
|---|---|
| Same syllabus indexed 4–5× (one PDF linked from every programme), and shared course pages repeated across programme PDFs | Two-level SHA-256 dedup: 36 PDFs → 15 documents; 556 sections → 408 → 1,544 chunks |
| One 2025 PDF corrupted during download → 0 characters | Re-downloaded; crawler now verifies every PDF yields text |
| Fixed 2,500-char chunks split courses apart; "Module 4" chunks lost their course name | Course-aware sectioning + a contextual header on every chunk |
| `all-MiniLM-L6-v2` truncates at 256 tokens: most of each chunk was never embedded | `bge-small-en-v1.5` (512 tokens) with ~350-token chunks |
| BM25 tokenised with `split(" ")` | Regex tokenizer with stopwords; keeps codes like `m4220252` |
| Dedup + rerank only (no real fusion) | Reciprocal Rank Fusion, then cross-encoder |
| Follow-ups ("which course is it for?") failed | LLM query condensation using chat history |
| Hallucinated syllabus facts | Grounding rules + mandatory `[S#]` citations + refusal behaviour |
| 5 questions, model judging itself, 5.00/5 | 50-question golden set, retrieval ablation (Hit@k/MRR), separate judge model, latency |
| Terminal only | Streaming FastAPI + web UI + Docker |
| No fine-tuning | Embedder fine-tuning + QLoRA (RAFT-style) + Ollama export |
