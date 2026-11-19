# 00 · How it works — from a question to an answer

> Read this first. It follows **one real question** through every layer of the
> system, using the actual values measured on 2026-10-23, then explains the
> project's peculiarities (what makes it different from a basic RAG demo) and
> how each one was achieved. The numbered chapters (01–11) go deeper into each layer.

The question we follow:

```
You ❯ give me the full syllabus of Web Engineering
```

---

## The whole flow on one page

```
 OFFLINE — done once by `python ingest.py` (≈6 min)
 ─────────────────────────────────────────────────
 36 PDFs ─► extract text ─► clean ─► dedupe documents (15) ─► split into course sections (556)
        ─► dedupe sections (408) ─► mark modules + parse credits ─► sliding-window chunks (1,521)
        ─► add contextual header to every chunk
        ─► embed with BGE ─► ChromaDB          (dense index)
        ─► tokenize      ─► BM25 pickle        (sparse index)

 ONLINE — every question (`python chatbot.py` / web UI)
 ─────────────────────────────────────────────────────
 ①  read input ............ multi-line paste → one message
 ②  follow-up? ............ cue words → LLM rewrite; else weak retrieval → guarded rewrite
 ③  year filter ........... "2024" in the question → only 2024 syllabi
 ④  dense search .......... BGE vector → Chroma → top 25
 ⑤  sparse search ......... BM25 keywords → top 25
 ⑥  fuse .................. Reciprocal Rank Fusion → top 12
 ⑦  rerank ................ cross-encoder reads (question, chunk) pairs → scores
 ⑧  diversify ............. drop near-identical programme variants
 ⑨  confidence ............ best score < −6 → "weak match" warning
 ⑩  small-to-big .......... replace chunks by their WHOLE course section (budget 7,000 chars)
 ⑪  build prompt .......... rules + [S1..Sn] sources + trimmed history + question
 ⑫  generate .............. Llama 3.2 3B (Ollama) streams tokens
 ⑬  display ............... live preview → final Markdown panel once + sources table
 ⑭  log ................... data/chat_logs/YYYY-MM-DD.jsonl
```

---

## Part 1 · Offline: how the knowledge base is built

Code: [duk_tutor/ingest.py](../duk_tutor/ingest.py), [duk_tutor/pdf_processing.py](../duk_tutor/pdf_processing.py)

### 1.1 Extract text (PyMuPDF)
A PDF stores glyphs at x/y positions, not paragraphs. `page.get_text()` rebuilds
reading order with a newline at the end of every *visual* line, so the Web
Engineering header row comes out vertical:
```
M4220252
Web Engineering
3
400
2-1-0-0
```
`strip_page_number()` removes a bare number **only on the first or last line of a
page**. (An earlier rule, "delete every bare number", also deleted the credits `3`.)

### 1.2 Clean
`clean_text()` fixes smart quotes, joins visual lines into paragraphs, and replaces
the CO→PO mapping table (a long stream of digits) with `[CO-PO mapping table omitted]`.

### 1.3 Deduplicate documents (36 → 15)
DUK links **one** combined syllabus from every programme page. A SHA-256 hash of the
cleaned text detects identical files; they merge into one document whose
`programs` and `years` are lists.

### 1.4 Split into course sections
Regexes recognise the course header of each school's layout (4 layouts), e.g.
`Course Code Title of the course Credits Level Credit Split … M4220252 Web Engineering 3 400 2-1-0-0`.
Each course becomes a `Section`. **556 sections.**

### 1.5 Deduplicate sections (556 → 408)
Each 2026 programme also has its own PDF sharing most course pages. Sections are
hashed **whitespace-insensitively but number-sensitively**. Identical copies merge,
but a course whose credits changed between years stays separate (Generative AI:
**3 credits in 2025, 4 in 2026**).

### 1.6 Make structure explicit
Two problems the LLM had, fixed *in the data*:

| Raw text | Problem | Fix (`pdf_processing.py`) |
|---|---|---|
| `Web Engineering 3 400 2-1-0-0` | LLM said "Credits: 400" | `parse_course_facts()` → header line `Credits: 3 · Level: 400 · Credit split: 2-1-0-0 (Lecture-Lab-Seminar-Project)` |
| `Module Content 1 Design… 2 Introduction to Java Script… 3 Creational…` | LLM merged modules and numbered them wrong | `mark_modules()` → `Module 1: …` / `Module 2: …` — only for numbers **in sequence** 1, 2, 3… |

### 1.7 Chunk (sliding window)
Each section is cut into windows of **1,400 chars with 200 overlap**, about 350
tokens, so a chunk fits the embedder's 512-token limit. Web Engineering becomes **2 parts**.

### 1.8 Contextual header
Every chunk starts with:
```
School: School of Digital Sciences
Programmes: MSc IN COMPUTER SCIENCE WITH SPECIALIZATION IN DATA ANALYTICS; MSc IN DATA SCIENCE AND BIO-AI; …
Syllabus year(s): 2026
Course: Web Engineering (M4220252)
Credits: 3 · Level: 400 · Credit split: 2-1-0-0 (Lecture-Lab-Seminar-Project)

Module 4: Data Access with Django and Python, CRUD Operations with DJango, …
```
So even part 2 ("Module 4…") says which course, year and programmes it belongs to.

### 1.9 Two indexes
- **Dense:** each chunk → `bge-small-en-v1.5` → 384 numbers (unit length) → ChromaDB (HNSW, cosine).
- **Sparse:** each chunk → `tokenize()` (lowercase words, stopwords removed, codes like
  `m4220252` kept) → BM25 index, pickled together with all chunk texts and metadata.

Result: **15 documents · 408 sections · 1,521 chunks**, written to `data/`.

---

## Part 2 · Online: one question, step by step

Code: [duk_tutor/cli.py](../duk_tutor/cli.py) → [duk_tutor/tutor.py](../duk_tutor/tutor.py) → [duk_tutor/retriever.py](../duk_tutor/retriever.py) → [duk_tutor/llm.py](../duk_tutor/llm.py)

### ① Read the input — `cli.read_message()`
`input()` returns at the first Enter. If you paste 20 lines, the other 19 would
each become a separate question (that's how "Contributing to Stockfish" got asked).
After `input()` we **drain** the keyboard buffer: keys arriving within 50 ms are part of
the same paste and are joined into one message.

### ② Is it a follow-up? — `Tutor.prepare()`
LLMs and retrievers have no memory. "is it for which course" means nothing to a
search engine. Two paths:

| Path | When | What happens |
|---|---|---|
| **A** | history exists **and** the message has a reference cue (`it`, `this`, `module 2`, `each module`, `which course`…) | LLM rewrites it into a standalone query (`CONDENSE_PROMPT`, few-shot, JSON mode, temperature 0) |
| **B** | history exists, no cue, **and** retrieval on the original is weak | try an LLM rewrite, accept it **only if** it keeps ≥⅓ of the student's own words (`keeps_user_words`) **and** retrieves better |
| — | otherwise | use the question as typed |

Our question has no history, so it goes straight to search.

*Why so careful?* The 3B model turned "Contributing to Stockfish" into "Web
Engineering syllabus" even with examples. **The decision is made in code; the LLM
only writes the rewrite.**

### ③ Year filter — `detect_year()`
If exactly one year (e.g. "2024") is mentioned, search is limited to chunks flagged
`year_2024: True`. Our question names none, so all years are searched.

### ④ Dense search — `HybridRetriever.dense_search()`
```
"Represent this sentence for searching relevant passages: give me the full syllabus of Web Engineering"
   → BGE → q (384 numbers) → Chroma nearest neighbours → top 25 chunk ids
```
This finds meaning: "web dev course" would still land near Web Engineering.

### ⑤ Sparse search — `sparse_search()`
```
tokenize → ["full", "syllabus", "web", "engineering"] → BM25 scores for all 1,521 chunks → top 25
```
This finds exact words and codes (`M4220252`, `Django`).

### ⑥ Fuse — `reciprocal_rank_fusion()`
`score(chunk) = Σ 1/(60 + rank)` over both lists. A chunk ranked high in both wins.
The top **12** go to the reranker.

### ⑦ Rerank — cross-encoder
`ms-marco-MiniLM-L-6-v2` reads each `(question, chunk)` pair **together** and outputs
a relevance score. It is much sharper than comparing two separate vectors, but costs one
model pass per pair, hence only 12 (30 gave the same quality and was 2.7× slower).

### ⑧ Diversify — `diversify()`
Keep the best chunk per (course, part, year). The shared 2026 Web Engineering page and
the near-identical FinTech copy would otherwise both take slots.

### ⑨ Confidence — `is_confident()`
If the best rerank score is below **−6**, the sources are marked *weak*: the LLM is told
they're probably unrelated, and the CLI prints a yellow warning. The threshold comes from
measurement: real syllabus questions scored ≥ −2.85, off-topic ≤ −8. It's a **soft**
gate because typo questions ("sylllabus of webengineering", −9.9) also score low but
did retrieve the right course.

### ⑩ Small-to-big — `assemble_context()`
Search works best with **small** chunks; answering a "full syllabus" question needs the
**whole** course. For each top-ranked chunk we fetch all parts of its section, stitch
them in order (`stitch()` removes the 200-char overlap), and use the full section if it
fits the **7,000-char** budget.

Actual sources for our question:
```
S1  Web Engineering (M4220252) · 2026   part=all   ← both parts, stitched
S2  Web Engineering (M4220252) · 2025   part=all
S3  WEB TECHNOLOGIES (M3220223) · 2022  part=3
S4  Ethics in Data (M4221252) · 2024    part=5
```
Before this step existed, the LLM got "part 1 of the FinTech copy + part 2 of 2025…"
and concluded that module 4 and the references didn't exist.

### ⑪ Build the prompt
```
[system]  SYSTEM_PROMPT — tutor persona + grounding rules:
          syllabus facts MUST come from SOURCES, cite [S1], say so if missing,
          teaching may use general knowledge, Markdown, end with a check question
[history] last 4 messages, each trimmed to 600 chars
[user]    SOURCES (excerpts from DUK syllabus PDFs):
          [S1] School: … Course: Web Engineering (M4220252)
               Credits: 3 · Level: 400 · …
               Module 1: … Module 4: … References: …
          [S2] …
          ---
          STUDENT: give me the full syllabus of Web Engineering
          (Interpreted as: …)        ← only when the query was rewritten
```
Budget for the 4,096-token window: rules ≈ 450 + history ≈ 600 + sources ≈ 1,800 + answer.
History is trimmed because on overflow Ollama silently drops the **start**, which is our rules.

### ⑫ Generate — `LLM.stream()`
Ollama runs Llama 3.2 3B (4-bit GGUF) at temperature 0.3. `stream=True` returns a
**generator**: tokens arrive one by one, and the first one appeared after 14–25 s on
this laptop (part of the model runs on CPU when memory is tight).

### ⑬ Display
A transient live preview shows the last screenful while streaming. When it ends, the
full Markdown panel is printed **once**. (Redrawing a panel taller than the screen
used to leave a copy in the scrollback on every refresh.) Then comes the sources table with
Part / Year / Programme / score.

### ⑭ Log
One JSON line per turn in `data/chat_logs/`: question, search query, source ids,
answer, timings. That's how we diagnosed the Stockfish problem.

### The answer we got (abridged)
```
Credits: 3 · Level: 400
Module 1: Design, HTML5 …, CSS3 …, XML Schema, DOM and SAX
Module 2: Introduction to JavaScript … TypeScript, SPA, React, MERN
Module 3: Creational Design Patterns … Singleton … SOAP, REST, WSDL, Django MTV
Module 4: Data Access with Django … CRUD … REST API … Cache and Sessions … MVC … Microservices
References: 1. Jackson  2. Mille  3. Vincent, Django for Professionals
```
Answer fact recall **1.00** (8/8 required facts), credits correct, modules numbered correctly.

---

## Part 3 · How we evaluate (metrics)

Code: [evals/evaluate.py](../evals/evaluate.py). Details in [05-evaluation.md](05-evaluation.md), how-to in [11-testing.md](11-testing.md).

| Level | Metric | Question it answers | Needs LLM? |
|---|---|---|---|
| Retrieval | **Hit@k** | Is a chunk of the right course in the top k? | no |
| Retrieval | **MRR** | How high is the first right chunk? (1/rank, averaged) | no |
| Context | **Context fact recall** | Did the *specific facts* a complete answer needs reach the prompt? | no* |
| Context | **Complete-context rate** | % of questions where *all* required facts reached the prompt | no* |
| Context | **Query unchanged** | Did the rewriter leave a new topic alone? | rewrite only |
| Answer | **Answer fact recall** | Did those facts make it into the answer? | yes |
| Answer | **Faithfulness / relevance** (1–5) | LLM judge: grounded? on-topic? | yes |
| Answer | **Citation rate** | % of answers with `[S#]` | yes |
| Speed | **p50 / p95 latency, time-to-first-token** | typical / slow-tail speed | — |

\* multi-turn cases call the LLM only for the short rewrite.

**Why fact recall was added:** Hit@k was **1.00** while you were getting half a
syllabus. Hit@k checks *finding*, not *completeness*. Each completeness test case now lists
`must_include` facts, chosen from the **end** of courses (last module, references),
which is exactly where truncation hides.

### Results (2026-10-23)

Retrieval (46 golden questions):

| variant | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| dense | 0.85 | 0.98 | 0.91 |
| sparse (BM25) | 0.72 | 0.96 | 0.83 |
| hybrid RRF | 0.89 | 0.98 | 0.93 |
| **hybrid + rerank** | **0.96** | **1.00** | **0.97** |

Context completeness (11 cases: 6 full-syllabus, 4 follow-ups, 1 new-topic):

| configuration | context fact recall | complete-context rate |
|---|---|---|
| chunks only (what you experienced) | 0.76 | 40% |
| **+ small-to-big sections** | **1.00** | **100%** |

---

## Part 4 · Peculiarities of this project, and how we achieved each

| # | Peculiarity | Why a basic RAG fails here | How we solved it | Where |
|---|---|---|---|---|
| 1 | The same syllabus is published many times | top-6 = 6 copies of one chunk | **Two-level SHA-256 dedup** (documents, then sections; number-sensitive) | `ingest.load_documents`, `pdf_processing.dedupe_sections` |
| 2 | 4 different PDF layouts across schools/years | courses not detected → chunks without course names | One regex per layout; keep the one that finds most courses | `_COURSE_PATTERNS`, `split_into_sections` |
| 3 | A course's later parts don't name the course | "Module 4" chunk is anonymous | **Contextual header** on every chunk | `build_header` |
| 4 | Numbers without labels (`3 400 2-1-0-0`, `1 … 2 … 3 …`) | LLM misreads credits, misnumbers modules | Parse into **named fields** and **`Module N:` markers** | `parse_course_facts`, `mark_modules` |
| 5 | Questions ask for whole courses | top chunks = fragments of different years | **Small-to-big**: search small, answer with full sections | `assemble_context`, `full_section`, `stitch` |
| 6 | Course codes and exact jargon matter | embeddings are fuzzy on `M4220252` | **Hybrid search**: BM25 + dense, fused with **RRF** | `retriever.search` |
| 7 | Precision matters more than recall at the top | wrong course in S1 | **Cross-encoder rerank** of 12 candidates | `retriever.search` |
| 8 | Students type with typos and short follow-ups | "id it for which course" retrieves nothing | Cue-gated **query rewriting** + guarded fallback | `looks_like_followup`, `keeps_user_words`, `Tutor.prepare` |
| 9 | Small local LLM (3B) is unreliable at decisions | rewrote new topics into old ones | Decisions in **code**, LLM only generates; few-shot prompt | `tutor.py` |
| 10 | Off-topic or pasted text | irrelevant "sources" shown as if relevant | **Measured soft confidence gate** (−6) | `is_confident` |
| 11 | Hallucinated syllabus facts | "Web Engineering is NLP" | Grounding rules + **[S#] citations** + refusal behaviour | `SYSTEM_PROMPT` |
| 12 | 4 GB GPU, 7.4 GB RAM | model fails to load; jobs crash | `num_ctx` 4096, context budget, trimmed history, resumable ingestion, small batches | `config.py`, `ingest.py` |
| 13 | "Works" ≠ "complete" | Hit@k 1.00 while answers were half | **Fact-recall evals**, ablations, regression tests | `evals/`, `tests/` |
| 14 | Terminal quirks | pasted lines = many questions; duplicated panels | paste draining; transient live view + single render | `cli.py` |

### The method behind all of it
Every fix followed the same loop. It's the most valuable thing to learn from this project:

1. **Observe** a real failure (your pasted chat, the chat logs).
2. **Diagnose** by looking at the data at each layer (the PDF text, the chunks, the sources, the prompt).
3. **Measure** before choosing (score distributions for the threshold, `rerank_k` 30 vs 12).
4. **Fix the layer that's actually wrong**, often the data, not the model.
5. **Add a test** so it stays fixed (21 unit tests, golden + completeness sets).
6. **Re-measure** and accept trade-offs knowingly (e.g. "Module N:" markers cost Hit@1
   0.98 → 0.96 on one question, but made answers correct).

---

## Part 5 · Known limitations (good next exercises)

| Limitation | Effect | Idea |
|---|---|---|
| PDF line-break hyphenation ("Diffu- sion") | weaker matching for some words | de-hyphenate when the joined word exists elsewhere in the corpus |
| "module 4 of Web Engineering" ranks Semantic *Web* first | rank 2 instead of 1 (answer unaffected) | boost chunks whose `course_title` matches query words |
| 3B model on partial CPU | 14–60 s to first token | free RAM, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, or a GPU |
| Golden sets are small and hand-written | can't see small regressions | generate the synthetic set (`finetune/generate_dataset.py`) and add real failures from chat logs |
| No fine-tuning run yet | — | [06-fine-tuning.md](06-fine-tuning.md) |

---

## Try it yourself: watch each layer

```python
# python  (from the project folder)
from duk_tutor.retriever import HybridRetriever
from duk_tutor.tutor import Tutor, format_sources

r = HybridRetriever()
q = "give me the full syllabus of Web Engineering"
r.dense_search(q, 5)                 # ④ ids from the embedder
r.sparse_search(q, 5)                # ⑤ ids from BM25
hits = r.search(q, top_k=6)          # ⑥⑦⑧ fused, reranked, diversified
[(h.label, round(h.rerank_score, 2)) for h in hits]

t = Tutor(retriever=r)
search_query, sources, messages, timings = t.prepare(q, history=[])   # ②–⑪, no LLM call
print(format_sources(sources)[:2000])   # exactly what the LLM will read
print(messages[0]["content"][:500])     # the system prompt
```
