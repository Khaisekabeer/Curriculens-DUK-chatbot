# 11 · Testing — how to test, and how the test cases are defined

There are **four layers**, from fastest to slowest. Run the cheap ones often and the slow ones only when something important changes.

| Layer | What it checks | Needs models? | Needs Ollama? | Time | Command |
|---|---|---|---|---|---|
| 1. Unit tests | small pieces of logic (cleaning, chunking, RRF, API) | no | no | ~1 min | `pytest -q` |
| 2. Retrieval eval | does search find the right course? | yes (encoders) | no | ~2 min | `python evaluate.py` |
| 3. Generation eval | are the answers grounded and relevant? | yes | **yes** | slow (~1–3 min per question on CPU) | `python evaluate.py --generate --limit 5` |
| 4. Manual smoke test | does it feel right in real use? | yes | yes | you decide | `python chatbot.py` |

---

## 1. Unit tests (`tests/`)

### Run
```bash
pip install -r requirements-dev.txt
pytest -q                               # everything
pytest tests/test_api.py -v             # one file, verbose
pytest -k followup -v                   # only tests whose name contains "followup"
```

### How a unit test is defined
pytest finds files named `test_*.py` and runs every function named `test_*`.
A test is **Arrange → Act → Assert**:

```python
def test_followup_gate_rewrites_references_but_not_new_topics():
    from duk_tutor.tutor import looks_like_followup          # Arrange: what we test
    assert looks_like_followup("id it for which course")     # Act + Assert: expected True
    assert not looks_like_followup("Contributing to Stockfish")   # expected False
```
If any `assert` is false, the test fails and pytest shows the values.

### What each test file covers

| File | Tests | Why it exists |
|---|---|---|
| [test_pdf_processing.py](../tests/test_pdf_processing.py) | cleaning, course detection, chunk headers, tokenizer, page numbers, section dedup | the data bugs we found: lost credits, missed lowercase headers, duplicates |
| [test_retrieval_logic.py](../tests/test_retrieval_logic.py) | RRF maths, year detection, confidence gate, follow-up gate, diversity filter | the Stockfish / repeated-sources problems |
| [test_api.py](../tests/test_api.py) | `/api/health`, `/api/chat`, SSE event order, input validation | the web API contract |

Key ideas:
- **Small fake inputs.** `SAMPLE` in `test_pdf_processing.py` is a tiny hand-written
  piece of syllabus text, so we know exactly what the right output is.
- **Fakes instead of real models.** `test_api.py` passes a `FakeTutor` into
  `create_app()`, so the API is tested in milliseconds without Ollama (*dependency injection*).
- **Regression tests.** Every bug we fixed got a test (e.g. "page-number removal must
  not delete the credits `3`"), so it can't come back silently.

### Add your own unit test
1. Pick the function (e.g. `tokenize` in `duk_tutor/pdf_processing.py`).
2. Write a tiny input and the output you expect.
3. Add to the right file:
   ```python
   def test_tokenize_lowercases():
       assert tokenize("DJANGO Models") == ["django", "models"]
   ```
4. `pytest -k tokenize_lowercases -v`

---

## 2. Retrieval eval (`evals/golden_set.jsonl`)

### Run
```bash
python evaluate.py                 # all retrieval questions
python evaluate.py --limit 10      # quick check
```
It prints the ablation table (dense / sparse / hybrid / hybrid+rerank) and saves a
JSON report in `evals/reports/`.

### How a golden test case is defined
One JSON object per line:
```json
{"question": "Which course teaches CRUD operations with Django and REST APIs?", "expected_course": "Web Engineering", "type": "topic"}
{"question": "Spatial Data Analytics syllabus in 2023", "expected_course": "Spatial Data Analytics", "year": "2023", "type": "title"}
{"question": "What is the capital of France?", "type": "out_of_scope"}
```

| Field | Meaning |
|---|---|
| `question` | what a student would type |
| `expected_course` | text that must appear in the retrieved chunk's `course_title` (case-insensitive) or equal its code. **Pass** = such a chunk is in the top results |
| `year` *(optional)* | the chunk must also belong to that syllabus year (and search is filtered to it) |
| `type` | label for analysis: `title`, `topic`, `code`, `paraphrase`, `teaching`, `out_of_scope` |

Questions without `expected_course` (`teaching`, `out_of_scope`) are skipped by
retrieval scoring and used only in the generation eval.

### Add a case
Append one line to `evals/golden_set.jsonl`. Good cases come from **real failures**
in `data/chat_logs/*.jsonl`, e.g. your typo query:
```json
{"question": "give me the sylllabus of webengineering", "expected_course": "Web Engineering", "type": "typo"}
```

---

## 3. Generation eval (slow; needs Ollama)

```bash
python evaluate.py --generate --limit 5                       # 5 questions only
python evaluate.py --generate --limit 5 --judge-model llama3.2:1b
```
For each question: the tutor answers → a judge LLM scores **faithfulness** and
**relevance** (1–5) → the code checks **citation** `[S#]` and timings.
Use `--limit` on this laptop: each answer takes 1–3 minutes on CPU.

---

## 4. Manual smoke test (the cases from our bug reports)

Run `python chatbot.py` and type these in order:

| # | Type | Expected |
|---|---|---|
| 1 | `give me the sylllabus of webengineering` | Web Engineering syllabus (code M4220252, 3 credits, modules). A yellow "weak match" note is OK, because typos lower the score |
| 2 | `Contributing to Stockfish` | `searched for` stays `Contributing to Stockfish` (no rewrite); answer says it's not in the syllabus |
| 3 | `id it for which course` | `↳ searched for: Which programmes offer Web Engineering…`; answer lists the programmes |
| 4 | paste 3 lines at once | `(pasted 3 lines → sent as one message)`, **one** answer |
| 5 | any long answer | the answer panel appears **once** (no repeated copies) |
| 6 | `What is the fee structure for MSc Data Science?` | says it can't find it in the syllabus (no invented fees) |

Measured on 2026-10-22: cases 1, 2, 3 pass with the real LLM.

---

## When to run what

| You changed… | Run |
|---|---|
| any Python code | `pytest -q` |
| chunking, embedder, retrieval settings | `pytest -q`, re-ingest, `python evaluate.py` |
| prompts, LLM model, fine-tuned model | `python evaluate.py --generate --limit 5` + smoke test |
| the UI | smoke test in the browser (`uvicorn app:app`) |
