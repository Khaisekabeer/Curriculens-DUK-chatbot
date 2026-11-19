# 01 · Architecture — the big picture

## 1. What problem are we solving?

A plain LLM (ChatGPT, Llama…) has two problems for our use case:

1. **It doesn't know the DUK syllabus.** It was never trained on these PDFs, so if you
   ask "what is in module 4 of Web Engineering at DUK?" it will *guess*. A
   confident guess is called a **hallucination**.
2. **Its knowledge is frozen.** Syllabi change every year; retraining a model each
   year is expensive.

**RAG (Retrieval-Augmented Generation)** fixes both: *before* the LLM answers, we
**retrieve** the relevant syllabus text and paste it into the prompt. The LLM then
answers *from that text* (an "open-book exam" instead of a "closed-book exam").
When the syllabus changes we just re-index the PDFs; no retraining is needed.

## 2. The two phases

```
OFFLINE (once, or when PDFs change)                    ONLINE (every question)
───────────────────────────────────                    ──────────────────────────────────────
crawl.py      DUK website ─► data/pdfs/*.pdf           question
                                │                         │
ingest.py     extract text ─► clean ─► dedupe             ├─► condense with history  (tutor.py)
              ─► split into courses ─► chunks             ├─► dense search   (Chroma)
              ─► embed (BGE) ─► ChromaDB                  ├─► sparse search  (BM25)
              ─► tokenize    ─► BM25 index                ├─► RRF fusion → cross-encoder rerank
                                                          ├─► build prompt with [S1..S6]
                                                          └─► LLM streams answer (Ollama)
```

The offline phase is the **indexing pipeline**. The online phase is the **query
pipeline**. Production RAG systems always have these two halves.

## 3. Components and why each exists

| Component | File | Job | Model / library |
|---|---|---|---|
| Crawler | [crawl.py](../crawl.py) | Download every syllabus PDF from duk.ac.in | requests, BeautifulSoup |
| PDF processing | [pdf_processing.py](../duk_tutor/pdf_processing.py) | Text extraction, cleaning, course sectioning, chunking, tokenizing | PyMuPDF, regex |
| Ingestion | [ingest.py](../duk_tutor/ingest.py) | Build both indexes | sentence-transformers, ChromaDB, rank_bm25 |
| Retriever | [retriever.py](../duk_tutor/retriever.py) | Find the best 6 chunks for a query | BGE bi-encoder, BM25, MiniLM cross-encoder |
| LLM client | [llm.py](../duk_tutor/llm.py) | Talk to the Ollama server | ollama |
| Tutor | [tutor.py](../duk_tutor/tutor.py) | Orchestrate one turn (condense → retrieve → prompt → generate) | — |
| Interfaces | [cli.py](../duk_tutor/cli.py), [api.py](../duk_tutor/api.py), [static/index.html](../duk_tutor/static/index.html) | Terminal, HTTP API, browser UI | rich, FastAPI |
| Evaluation | [evals/evaluate.py](../evals/evaluate.py) | Measure retrieval and answer quality | — |
| Fine-tuning | [finetune/](../finetune/) | Improve the embedder and the LLM on our domain | sentence-transformers, PEFT, TRL |
| Config | [config.py](../duk_tutor/config.py) | One place for every setting | pydantic-settings |

## 4. Four models, four jobs

Beginners are often surprised that a "chatbot" contains **four** neural networks:

| Model | Size | Type | Called |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | 33 M params | **Bi-encoder** (embedder) | once per chunk at ingest, once per query |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 22 M params | **Cross-encoder** (reranker) | 12× per query |
| `llama3.2` (3B, 4-bit) | 3.2 B params | **Decoder-only LLM** | 1–2× per query (condense + answer) |
| (optional) `duk-tutor` | 1B + LoRA | Fine-tuned LLM | replaces llama3.2 |

The small encoders are *specialists* (fast, good at one thing: similarity). The
LLM is a *generalist* (slow, can write and reason). Chapter 03 explains the
difference between encoders and decoders.

## 5. Design principles used

- **Single source of behaviour.** CLI, API and evals all call `Tutor`, so they can
  never drift apart. (The v1 eval re-implemented parts of the chatbot.)
- **Configuration through the environment.** No hard-coded hosts or model names;
  this is what makes Docker possible ("12-factor app" principle).
- **Load heavy things once.** Models load at startup (`lifespan` in the API), never per request.
- **Fail soft.** If query rewriting fails, use the original query. If Ollama is
  down, the API still answers `/api/health` and the UI shows a clear message.
- **Measure, don't guess.** Every change in this project was checked with the eval
  harness (chapter 05).

## 6. How a request flows through the code

Follow this path with the files open. It is the best way to learn the codebase.

1. Browser `fetch("/api/chat/stream")` → [api.py](../duk_tutor/api.py) `chat_stream()`
2. → `Tutor.stream()` in [tutor.py](../duk_tutor/tutor.py)
3. → `Tutor.prepare()` → `condense()` → `LLM.chat()` ([llm.py](../duk_tutor/llm.py)) rewrites a follow-up
4. → `HybridRetriever.search()` ([retriever.py](../duk_tutor/retriever.py)): `dense_search` + `sparse_search` → `reciprocal_rank_fusion` → `reranker.predict`
5. → prompt built from `SYSTEM_PROMPT` + `format_sources()` + history
6. → `LLM.stream()` yields tokens → `Tutor.stream()` yields `{"type":"token"}` events
7. → `api.py` turns each event into an SSE line `data: {...}\n\n`
8. → the browser appends tokens and re-renders Markdown

## 7. Hardware reality check (this laptop)

| Resource | Value | Consequence |
|---|---|---|
| RAM | 7.4 GB, often ~1 GB free | Small embedding batches; resumable ingestion; keep Ollama on the host when using Docker |
| GPU | GTX 1650, 4 GB VRAM | Ollama uses it for llama3.2. LLM fine-tuning: only a 1B model, and only with **CUDA PyTorch** |
| PyTorch | CPU build (`2.11.0+cpu`) | Encoders run on CPU (fine); QLoRA needs CUDA torch or Colab |

Engineering always happens inside constraints. Knowing yours is part of the job.
