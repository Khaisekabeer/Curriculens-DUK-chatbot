# 02 · Data pipeline — from website to chunks

> "Garbage in, garbage out." In RAG, most quality problems are **data** problems,
> not model problems. This chapter is where most of v2's improvement came from.

## 1. Crawling — [crawl.py](../crawl.py)

The crawler does a **breadth-first search (BFS)** over each school's pages:

```
queue = [school_url]
while queue:
    url = queue.pop(0)            # FIFO → breadth-first
    if visited: continue
    html = get(url)
    if page mentions "SYLLABUS": find year links (2022…2026) → download PDFs
    queue += links that stay inside this school's URL path
```

Good-citizen practices it follows:
- **Rate limiting:** `time.sleep(1.0)` between requests, so we don't hammer the university server.
- **Retries with backoff:** `urllib3.Retry(total=4, backoff_factor=1, status_forcelist=[429,500,…])`
  waits 1s, 2s, 4s… on temporary errors.
- **Identifying User-Agent** with a contact address.
- **Idempotent:** existing valid files are skipped, so re-running is cheap.

### Bug we found: a corrupted PDF
`data/pdfs/.../MSc_IN_COMPUTER_SCIENCE.../2025.pdf` started with
`%PDF-1.7\r\n%\xef\xbf\xbd…`. The bytes `EF BF BD` are the UTF-8 encoding of `�`
(the "replacement character"). Somewhere the binary file was treated as *text* and
re-encoded, which destroyed it. PyMuPDF extracted **0 characters**, so that whole
syllabus was invisible to the chatbot.

**Fix:** re-downloaded it, and the crawler now calls `pdf_is_readable()` (open the
bytes with PyMuPDF and require >100 characters of text) before saving or skipping
a file. **Lesson: validate data at the boundary where it enters your system.**

## 2. Text extraction — `extract_text()`

PDFs don't store "paragraphs". They store **glyphs at x/y positions**. PyMuPDF
(`page.get_text("text")`) reconstructs reading order and puts a newline at the end
of every *visual* line. So a table row becomes:

```
M4220252
Web Engineering
3
400
2-1-0-0
```

## 3. Cleaning — `clean_text()`

| Step | Why |
|---|---|
| Replace smart quotes/dashes (`’ – “`) with ASCII | Same word must produce the same tokens |
| **Re-join visual lines into paragraphs** (blank line = paragraph break, otherwise space) | Turns the vertical table above into `M4220252 Web Engineering 3 400 2-1-0-0`; chunks become ~30% denser |
| Replace the CO→PO mapping table with `[CO-PO mapping table omitted]` | It extracts as a meaningless stream of digits that wastes tokens and confuses the LLM |

The CO-PO regex shows a useful pattern, a *lazy match up to a lookahead*:
```python
r"Mapping of course outcomes with programme outcomes.*?(?=\bModule\b|\bUnit\b|$)"
#                                               ^^^ lazy: as little as possible
#                                                  ^^^^^^^^^^^^^^^^^^^^^^^^^ stop before "Module"
```

## 4. Deduplication — `load_documents()` in [ingest.py](../duk_tutor/ingest.py)

**Discovery:** DUK publishes *one combined syllabus per school* and links it from
every programme page. Five programmes × the same 2024 PDF = the same text five times.

```
36 PDFs  ──(SHA-256 of cleaned text)──►  15 unique documents
```

Why duplicates hurt retrieval: if the Web Engineering chunk exists 5× with
different programme labels, the top-6 results become *the same chunk 5 times*,
and every other relevant chunk gets pushed out.

How: hash the cleaned text (`hashlib.sha256`). Identical text → identical hash →
merge into one `SourceDocument` whose `programs` and `years` are *lists*. A hash is
a fixed-size "fingerprint"; comparing 64-character hashes is much cheaper than
comparing 150,000-character strings.

### Page numbers: a heuristic that deleted real data
Page numbers made identical course pages look different between PDFs (page 35 in
one, page 38 in another). The first fix was "drop every paragraph that is just a
1–3 digit number". It looked fine until we inspected the Web Engineering text:

```
before:  M4220252 Web Engineering 3 400 2-1-0-0
after:   M4220252 Web Engineering 400 2-1-0-0      ← the credits "3" were deleted!
```

The credits column is *also* a bare number. The correct fix (`strip_page_number()`)
removes a bare number **only on the first or last line of a page**, which is where page
numbers are printed. A unit test now guards this. **Lesson: after every cleaning
rule, look at real output, and write a test for the case that broke.**

## 5. Course-aware sectioning — `split_into_sections()`

**The old problem:** v1 cut text every 2,500 characters wherever it happened to
be. A chunk that started at "Module 4: Data Access with Django…" contained no
course name at all, so the bot answered "module details are not provided" (see
`conversation_history.md`, 2026-09-29).

**The fix:** every course page starts with a recognisable header. We wrote one regex
per school's layout:

| School / years | Header looks like |
|---|---|
| Digital Sciences 2023–26 | `Course Code Title of the course Credits Level … M4220252 Web Engineering 3 400` |
| Digital Sciences 2022 | `Course Code Course Name L-T-P … M1220121 Introduction to Computer Science 3-1-0-3` |
| Electronic Systems | `Course Title: Mixed Signal VLSI … Course Code: M4110040` |
| Informatics (Ecology) | `M3321010 Population … Ecology (2 credits)` |

`split_into_sections` tries every pattern and keeps the one that finds the most
courses (**a simple "best-of-N" strategy**). Edge cases we hit and fixed, each
found by *looking at the data*:
- a lowercase `Course code` on later pages → `re.IGNORECASE`
- credits written as `Nil` → `(?:\d{1,2}|Nil)`
- FinTech electives with **no course code** → the code group is optional `(?:CODE\s+)?`
- page numbers in the middle of a header row → `(?:\s+\d{1,3})?`
- course *list tables* also have "Course Code" headers → we only accept a section as a
  course if it mentions outcomes/modules/references

Result: ~40–50 courses detected per Digital Sciences syllabus.

### Section-level deduplication — `dedupe_sections()`
Document dedup only merges *identical PDFs*. But each 2026 programme (FinTech,
Bio-AI, GIS, …) has its *own* PDF, and they share most course pages word for word. So
"Web Engineering 2026" still existed 5 times, and a live test returned 6 sources
that were all the same course.

The fix is to dedupe again at the **section** level:
```python
key = sha256(re.sub(r"\s+", " ", section.text))   # whitespace-insensitive, number-SENSITIVE
```
- *Whitespace-insensitive*: the same words with a newline in one PDF and a space in another merge.
- *Number-sensitive*: a course whose credits changed between years (3 → 4) stays
  separate. Merging it would show one year's credits for both years.

Merged sections get the **union** of programmes and years in their metadata.

```
556 sections → 408 unique (386 course pages) → 1,544 chunks   (was 2,006)
```
Web Engineering is now stored 3 times (2025 version, 2026 shared by four
programmes, and the FinTech 2026 variant whose text really differs) instead of ~8.

## 6. Chunking — `sliding_window()` and `chunk_document()`

Inside each course section we use a **sliding window**:

```
size = 1400 chars (~350 tokens), overlap = 200 chars

|<------ chunk 1 ------>|
                   |<------ chunk 2 ------>|
                   ^^^^ overlap: a sentence cut at a boundary still appears whole in one chunk
```

It prefers to cut at a newline, then `". "`, `"; "`, `", "` in the second half of
the window, so chunks end at natural boundaries.

**Why 1,400 characters?** The embedder reads at most **512 tokens**
(≈ 4 characters per token in English). The v1 embedder (`all-MiniLM-L6-v2`) read only
**256 tokens** and silently ignored the rest of each 2,500-char chunk, so
roughly 60% of the text was never embedded. *Chunk size must fit the model's window.*

### Contextual chunk headers
Every chunk is prefixed with:

```
School: School of Digital Sciences
Programmes: MSc IN DATA SCIENCE AND FINTECH; ...
Syllabus year(s): 2026
Course: Web Engineering (M4220252)

<chunk body>
```

Now even the "Module 4" chunk *says* it is Web Engineering, for the embedder
(better vectors), for BM25 (keyword "web" matches) and for the LLM (it knows what
it's reading). This is a cheap technique with a big effect, sometimes called
*contextual retrieval*.

## 7. Metadata and filters

Each chunk stores metadata: `course_code`, `course_title`, `years`, `programs`,
`school`, `source_pdf`… ChromaDB only allows **scalar** metadata values (str, int,
bool), not lists, so for year filtering we store one flag per year:

```python
{"years": "2025,2026", "year_2025": True, "year_2026": True}
# query-time filter:  where={"year_2025": True}
```

## 8. Outputs of ingestion

| File | Contents | Used by |
|---|---|---|
| `data/vectordb/` | ChromaDB: vectors + texts + metadata | dense search |
| `data/bm25_index.pkl` | BM25 object + ids/texts/metadata (pickled) | sparse search, chunk lookup |
| `data/chunks.jsonl` | one JSON per chunk | evals, fine-tuning data generation |

**Resumability:** embedding 2,000 chunks on a CPU with little RAM crashed twice with
out-of-memory. Ingestion now embeds 64 chunks at a time, writes each slice to
Chroma immediately, and `--resume` skips ids already stored. This **checkpointing**
pattern matters for any long job.

## Exercises
1. Run `python -c "from duk_tutor.pdf_processing import *; ..."` on one PDF and print its sections.
2. Change `chunk_size` to 700 and 2,800, re-ingest, run `python evaluate.py`. What happens to MRR?
3. Find a course the splitter misses (look for big sections) and add a regex.
