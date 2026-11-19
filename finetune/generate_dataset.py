"""
Step 1 of fine-tuning: generate a SYNTHETIC training set from our own chunks.

For every course chunk we ask the local LLM:
    "Write 3 questions a student could ask that THIS text answers,
     plus a grounded answer for each."

Output (one JSON object per line):
    {"question", "answer", "chunk_id", "course_title", "years"}

    data/finetune/qa_pairs.jsonl     everything generated (resumable)
    data/finetune/train.jsonl        ~90% of COURSES
    data/finetune/test.jsonl         ~10% of COURSES (never seen in training)

We split by *course*, not by question: if questions about the same chunk were
in both train and test, the test score would be inflated (data leakage).

Usage
    python -m finetune.generate_dataset --limit 20          # quick try
    python -m finetune.generate_dataset                     # everything (hours on CPU)
    python -m finetune.generate_dataset --split-only        # just redo the split
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rich.console import Console
from rich.progress import track

from duk_tutor.config import get_settings
from duk_tutor.llm import LLM

console = Console()
OUT_DIR = Path("data/finetune")

GEN_PROMPT = """\
You create training data for a university syllabus assistant.
Read the SYLLABUS EXCERPT and write {n} different questions that a student might \
ask and that this excerpt answers. Mix styles: direct ("What are the outcomes of \
X?"), topic-based without the course name ("Which course teaches Y?"), and \
detail questions (credits, modules, references). Each answer must use ONLY facts \
from the excerpt, be 1-4 sentences, and name the course.

Return JSON: {{"pairs": [{{"question": "...", "answer": "..."}}]}}"""


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def generate(limit: int | None, per_chunk: int, seed: int) -> None:
    settings = get_settings()
    llm = LLM(settings)
    chunks = [c for c in load_chunks(settings.data_dir / "chunks.jsonl") if c["metadata"]["course_title"]]
    random.Random(seed).shuffle(chunks)
    if limit:
        chunks = chunks[:limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "qa_pairs.jsonl"

    # Resumable: skip chunks we already processed in an earlier run
    done = set()
    if out_path.exists():
        done = {json.loads(l)["chunk_id"] for l in open(out_path, encoding="utf-8") if l.strip()}
    todo = [c for c in chunks if c["id"] not in done]
    console.print(f"{len(chunks)} course chunks · {len(done)} done · {len(todo)} to go · model {llm.model}")

    with open(out_path, "a", encoding="utf-8") as f:
        for chunk in track(todo, description="Generating Q&A...", console=console):
            try:
                raw = llm.chat(
                    [
                        {"role": "system", "content": GEN_PROMPT.format(n=per_chunk)},
                        {"role": "user", "content": f"SYLLABUS EXCERPT:\n{chunk['text']}"},
                    ],
                    temperature=0.7,          # some variety in phrasing
                    json_mode=True,
                )
                pairs = json.loads(raw).get("pairs", [])
            except Exception as e:
                console.print(f"[yellow]skip {chunk['id']}: {e}[/yellow]")
                continue

            for p in pairs[:per_chunk]:
                q, a = str(p.get("question", "")).strip(), str(p.get("answer", "")).strip()
                if len(q) < 10 or len(a) < 10:
                    continue     # basic quality filter
                f.write(json.dumps({
                    "question": q,
                    "answer": a,
                    "chunk_id": chunk["id"],
                    "course_title": chunk["metadata"]["course_title"],
                    "years": chunk["metadata"]["years"],
                }, ensure_ascii=False) + "\n")
            f.flush()


def split(test_fraction: float, seed: int) -> None:
    rows = [json.loads(l) for l in open(OUT_DIR / "qa_pairs.jsonl", encoding="utf-8") if l.strip()]
    courses = sorted({r["course_title"].lower() for r in rows})
    random.Random(seed).shuffle(courses)
    test_courses = set(courses[: max(1, int(len(courses) * test_fraction))])

    train = [r for r in rows if r["course_title"].lower() not in test_courses]
    test = [r for r in rows if r["course_title"].lower() in test_courses]
    for name, data in (("train", train), ("test", test)):
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    console.print(f"[green]✓[/green] {len(train)} train / {len(test)} test pairs "
                  f"({len(courses) - len(test_courses)} / {len(test_courses)} courses)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only N chunks (for a quick try)")
    ap.add_argument("--per-chunk", type=int, default=3)
    ap.add_argument("--test-fraction", type=float, default=0.1)
    ap.add_argument("--split-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.split_only:
        generate(args.limit, args.per_chunk, args.seed)
    split(args.test_fraction, args.seed)
