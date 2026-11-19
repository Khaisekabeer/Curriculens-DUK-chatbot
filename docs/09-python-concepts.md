# 09 · Python concepts used in this project

Each concept: what it is → a tiny example → where it appears in our code.

## 1. Packages, modules and `python -m`
A **module** is a `.py` file; a **package** is a folder with `__init__.py`.
```bash
python -m duk_tutor.ingest      # run the module *as part of the package*
```
`-m` puts the project root on `sys.path`, so `from .config import …` (a **relative
import**: "from my own package") works. Running `python duk_tutor/ingest.py`
directly would break relative imports. That's why the root has tiny shortcut files
(`ingest.py`, `chatbot.py`).

`if __name__ == "__main__":` runs code only when the file is executed directly,
not when it is imported (by tests, for example).

## 2. Type hints
```python
def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
```
Python doesn't enforce hints at runtime, but editors, linters and **Pydantic/FastAPI**
use them. `int | None` = "an int or None" (Python 3.10+).
`from __future__ import annotations` lets us use modern hint syntax everywhere.

## 3. Dataclasses
```python
@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    rerank_score: float | None = None
    ranks: dict = field(default_factory=dict)
```
They auto-generate `__init__`, `__repr__` and `__eq__`. **`field(default_factory=dict)`**:
never write `ranks: dict = {}`, because one dict would be *shared* by every instance
(the mutable default argument trap). `@property` (e.g. `RetrievedChunk.label`) is
a method you access like an attribute.

## 4. Generators and `yield`
```python
def stream(self, messages):
    for part in self.client.chat(..., stream=True):
        yield part["message"]["content"]
```
A function with `yield` returns a **generator**: it produces values *lazily*, one at a
time, pausing between them. That's what makes streaming possible end to end:
Ollama → `LLM.stream` → `Tutor.stream` → SSE → browser. `next(events)` in
[cli.py](../duk_tutor/cli.py) pulls just the first event (the sources).

## 5. Comprehensions
```python
chunks = [c for doc in documents for c in chunk_document(doc, size, overlap)]   # nested loop
dense_rank = {cid: r for r, cid in enumerate(dense, 1)}                          # dict comprehension
n = len({(m["doc_id"], m["course_title"]) for m in metas})                        # set → unique count
```

## 6. `enumerate`, `zip`, `sorted(key=…)`, lambda
```python
for rank, doc_id in enumerate(ranked, start=1): ...          # index + item
for m, begin, end in zip(matches, bounds, bounds[1:]): ...   # walk 3 lists in parallel
sorted(fused, key=fused.get, reverse=True)                   # sort dict keys by value
results.sort(key=lambda r: r.rerank_score, reverse=True)
```
`zip(bounds, bounds[1:])` is a classic idiom for **consecutive pairs**: (b0,b1), (b1,b2)…

## 7. Context managers (`with`)
```python
with open(path, "w", encoding="utf-8") as f: ...
with pymupdf.open(path) as doc: ...
with console.status("Searching..."): ...
@asynccontextmanager
async def lifespan(app): setup; yield; teardown
```
`with` guarantees cleanup (closing files, stopping spinners) even if an exception occurs.
Always pass `encoding="utf-8"`: Windows defaults to cp1252, which crashed one of
our scripts on the character `❖`.

## 8. `lru_cache` as a singleton
```python
@lru_cache
def get_settings() -> Settings:
    return Settings()
```
The first call creates it; later calls return the cached object, so settings are
read once and shared.

## 9. pydantic-settings
```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DUK_", env_file=".env")
    top_k: int = 6
```
`DUK_TOP_K=8` in the environment → `settings.top_k == 8` (converted to int and
validated). One class documents *and* validates all configuration.

## 10. Regular expressions
```python
re.compile(r"(?P<code>\b[A-Z]{1,5}\d{5,8}\b)\s+(?P<title>[A-Za-z][^\n]{2,120}?)", re.IGNORECASE)
```
| Piece | Meaning |
|---|---|
| `r"..."` | raw string: backslashes are not escapes |
| `(?P<name>…)` | named group → `m.group("code")` |
| `\b` | word boundary |
| `{2,120}?` | 2–120 times, **lazy** (as few as possible) |
| `(?:…)?` | optional group that doesn't capture |
| `(?=…)` | lookahead: "followed by", without consuming |
| `re.DOTALL` / `re.MULTILINE` | `.` matches newline / `^` matches at each line start |

Practise them at regex101.com with real lines from the PDFs.

## 11. `pathlib`
```python
PDF_DIR = Path("data/pdfs")
for p in sorted(PDF_DIR.rglob("*.pdf")): p.parts, p.stem, p.parent.name
```
Works with `/` on every OS, which avoids `\\` vs `/` bugs on Windows.

## 12. Serialisation: JSON Lines and pickle
- **JSONL** (one JSON object per line): appendable, streamable, human-readable. Used for
  chunks, datasets, chat logs. Appending a line is how our generator is *resumable*.
- **pickle** saves arbitrary Python objects (the BM25 index). It's fast but **unsafe
  with untrusted files** (unpickling can run code), so only load pickles you created.

## 13. Error-handling philosophy
```python
try:
    rewritten = json.loads(raw).get("query", "")
except Exception:
    return query            # degrade gracefully
```
Catch errors where you can do something sensible (fall back), and let them crash
where you can't (missing index → `sys.exit` with a clear message).

## 14. Testing with fakes
```python
class FakeTutor:
    def stream(self, query, history, year=None):
        yield {"type": "token", "text": "Hello"}
TestClient(create_app(tutor=FakeTutor()))
```
Tests should be fast and deterministic. Instead of loading models and calling
Ollama, we **inject** a fake with the same methods (*duck typing*: "if it quacks like
a tutor…"). The API code is tested in milliseconds. Run `pytest -v`.

## 15. `argparse` for CLIs
```python
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()
```
It gives you `--help` for free: try `python -m finetune.train_llm_qlora --help`.
