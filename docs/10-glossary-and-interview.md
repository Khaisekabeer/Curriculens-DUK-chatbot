# 10 · Glossary & interview prep

## Glossary

| Term | Plain meaning |
|---|---|
| **RAG** | Retrieve relevant documents, put them in the prompt, then generate |
| **Hallucination** | Fluent, confident, false output |
| **Grounding** | Making the model's claims traceable to provided sources |
| **Token** | A sub-word unit the model reads/writes (~¾ of an English word) |
| **Context window** | Max tokens (prompt + output) the model handles at once |
| **Embedding** | A vector representing meaning; similar texts → nearby vectors |
| **Bi-encoder** | Encodes query and document separately → fast vector search |
| **Cross-encoder** | Reads query+document together → accurate relevance score, slow |
| **Cosine similarity** | Angle-based similarity of two vectors (1 = same direction) |
| **ANN / HNSW** | Approximate nearest-neighbour search using a layered graph |
| **BM25** | Keyword relevance formula using term frequency, IDF, length normalisation |
| **IDF** | Inverse document frequency: rarer words weigh more |
| **Sparse vs dense** | Vocabulary-sized mostly-zero vectors vs small learned vectors |
| **RRF** | Fuse ranked lists by summing 1/(k+rank) |
| **Reranking** | Second, more precise scoring pass over the top candidates |
| **Chunking** | Splitting documents into retrievable pieces |
| **Contextual header** | Metadata text prepended to each chunk (course, year…) |
| **Deduplication** | Removing identical content (here via SHA-256 hashing) |
| **Query condensation** | Rewriting a follow-up into a standalone query using history |
| **Temperature / top-p** | Sampling randomness controls |
| **TTFT** | Time to first token, i.e. perceived latency |
| **p50 / p95** | Median / 95th-percentile latency |
| **Hit@k / MRR** | Retrieval metrics: found in top k / mean reciprocal rank |
| **Ablation** | Removing a component to measure its contribution |
| **LLM-as-a-judge** | Using an LLM to grade outputs with a rubric |
| **Self-preference bias** | A model judging its own outputs too favourably |
| **Data leakage** | Test information leaking into training → inflated scores |
| **Fine-tuning** | Continuing training of a pre-trained model on task data |
| **Contrastive learning / MNRL** | Pull matching pairs together, push others apart; in-batch negatives |
| **LoRA** | Train small low-rank matrices B·A instead of the full weights |
| **QLoRA** | LoRA on top of a 4-bit-quantized frozen base model |
| **Quantization / NF4 / GGUF** | Storing weights in fewer bits / 4-bit normal-float / llama.cpp model file format |
| **Gradient accumulation** | Sum gradients over several small batches before one update |
| **Gradient checkpointing** | Recompute activations to save memory |
| **RAFT** | Fine-tuning with gold + distractor documents for RAG behaviour |
| **SSE** | Server-Sent Events: one-way HTTP streaming |
| **Docker image / container / volume** | Template / running instance / persistent storage |
| **Multi-stage build** | Build in one image, ship only results in a clean one |
| **Healthcheck** | Command Docker runs to decide if a container is healthy |

## Interview questions you should be able to answer

**1. Walk me through your system.**
Crawler → PyMuPDF extraction → cleaning → SHA-256 dedup (36→15 docs) → course-aware
chunks with contextual headers → BGE embeddings in Chroma + BM25 → at query time:
LLM query condensation → dense + sparse → RRF → cross-encoder rerank → top-6 with
`[S#]` citations → Llama 3.2 via Ollama, streamed over SSE. Evaluated with a
golden set (Hit@k/MRR ablation + LLM judge + latency). Embedder fine-tuned with
MNRL; LLM fine-tuned with QLoRA on RAFT-style synthetic data. Dockerised.

**2. Why hybrid retrieval instead of only embeddings?**
Embeddings handle paraphrase but are fuzzy on exact identifiers (course codes);
BM25 is the opposite. RRF combines them without score calibration. Show the ablation numbers.

**3. Why a cross-encoder, and why not use it for everything?**
Joint attention over query+passage gives much better relevance, but nothing can be
precomputed, so cost is O(candidates) model passes. Use it only on ~30 candidates.

**4. How did you choose chunk size?**
It's bounded by the embedder's 512-token window. The v1 model silently truncated at
256. Chunks follow course boundaries, and each gets a contextual header. Validated with the eval.

**5. How do you reduce hallucinations?**
Better retrieval (dedup, sectioning, rerank) · explicit grounding rules ·
mandatory citations · refusal when the sources lack the answer · RAFT fine-tuning with
no-gold examples · measured with faithfulness and citation rate.

**6. How did you evaluate? What are the weaknesses of LLM-as-a-judge?**
Two levels. Objective retrieval metrics on a labelled golden set (ablation), and a
judge for faithfulness/relevance. Judge weaknesses: self-preference, leniency,
position/verbosity bias, non-determinism. Mitigations: different judge model,
temperature 0, rubric with anchors, JSON output, plus programmatic metrics.

**7. LoRA: how does it work and why does it save memory?**
W' = W + (α/r)BA, with W frozen; only A (r×d) and B (d×r) train. Gradients and Adam
states exist only for ~1% of the parameters. QLoRA also stores W in 4-bit NF4.

**8. When would you fine-tune vs use RAG?**
RAG for changing facts and attribution; fine-tuning for behaviour, format, style and
domain-specific retrieval. They complement each other.

**9. How do you stream tokens to a browser?**
Generator chain from Ollama to a FastAPI StreamingResponse with `text/event-stream`.
The browser reads it with `fetch` + `ReadableStream`, buffering partial events. A sync
generator runs in a threadpool so it doesn't block the event loop.

**10. How did you containerise it?**
Multi-stage Dockerfile, CPU-only torch, models baked in with HF offline mode,
non-root user, healthcheck, deps-before-code layer order. Compose with an Ollama
service, a one-shot model-pull job, `depends_on` health conditions, volumes for
data/models, GPU overlay.

**11. What would you do next?**
Bigger human-verified golden set · semantic caching of frequent questions · table
extraction for credit structures · per-programme filters · auth + rate limiting ·
CI with eval gates (fail the build if MRR drops) · observability (traces per stage).

## Resume bullets (updated for v2)

- Built a **hybrid RAG tutor** over 36 university syllabus PDFs (1,544 chunks):
  BGE dense retrieval + BM25, **Reciprocal Rank Fusion** and **cross-encoder reranking**,
  with LLM query condensation for multi-turn follow-ups.
- Fixed data-quality issues that were hurting retrieval: **two-level SHA-256 deduplication** (36 PDFs → 15 docs; 2,006 → 1,544 chunks),
  **course-aware chunking with contextual headers**, and a corrupted-PDF validator;
  replaced an embedder that silently truncated 60% of each chunk.
- Designed an **evaluation harness**: 50-question golden set, **Hit@k/MRR retrieval ablation**,
  LLM-as-a-judge (faithfulness, relevance), citation rate and p50/p95 latency, with JSON reports.
- **Fine-tuned** the embedder (contrastive MNRL on synthetic, course-split data) and
  Llama 3.2 with **QLoRA (4-bit NF4)** using RAFT-style distractor/refusal examples;
  deployed the adapter through an Ollama Modelfile.
- Shipped a **streaming FastAPI (SSE) service + web UI**, **Dockerised** with multi-stage
  builds, a non-root runtime, healthchecks and Docker Compose (Ollama + app, GPU overlay); unit-tested with dependency injection.

(Fill in your measured numbers from `evals/reports/` before using these.)
