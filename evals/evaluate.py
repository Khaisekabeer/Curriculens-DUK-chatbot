"""
Evaluation harness for the DUK Tutor.

Two levels, because a RAG system can fail in two different places:

1. RETRIEVAL (fast, no LLM, fully objective)
   Did the right course chunk come back?  → Hit@1, Hit@3, Hit@5, MRR
   Run as an ABLATION: dense-only vs sparse-only vs hybrid vs hybrid+rerank,
   so you can *prove* each component earns its place.

2. GENERATION (slow, uses an LLM judge)
   Is the answer grounded in the sources (faithfulness)? Does it answer the
   question (relevance)? Does it cite [S#]? How long did it take?

Usage
    python -m evals.evaluate                       # retrieval only
    python -m evals.evaluate --generate            # + answers and judge
    python -m evals.evaluate --generate --judge-model qwen2.5:7b
    python -m evals.evaluate --dataset data/finetune/test.jsonl   # synthetic set
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.progress import track
from rich.table import Table

from duk_tutor.config import get_settings
from duk_tutor.retriever import HybridRetriever, reciprocal_rank_fusion

console = Console()
EVAL_DIR = Path(__file__).parent
REPORT_DIR = EVAL_DIR / "reports"


# ============================================================
# DATA
# ============================================================

def load_dataset(path: Path) -> list[dict]:
    """
    Each line is JSON with a question and what *should* be retrieved:
        {"question": ..., "expected_course": "Web Engineering", "year": "2026"}
    or  {"question": ..., "chunk_id": "ab12...-s010-c00"}   (synthetic set)
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_relevant(item: dict, chunk_id: str, metadata: dict) -> bool:
    if item.get("chunk_id"):
        return chunk_id == item["chunk_id"]
    expected = item.get("expected_course", "").lower()
    if not expected:
        return False
    title_ok = expected in metadata.get("course_title", "").lower() or (
        expected == metadata.get("course_code", "").lower()
    )
    year_ok = not item.get("year") or item["year"] in metadata.get("years", "")
    return title_ok and year_ok


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def first_relevant_rank(item: dict, ranked_ids: list[str], r: HybridRetriever) -> int | None:
    for rank, cid in enumerate(ranked_ids, 1):
        if is_relevant(item, cid, r.metadatas[r.index_of[cid]]):
            return rank
    return None


def retrieval_metrics(ranks: list[int | None]) -> dict:
    """
    Hit@k  = fraction of questions with a relevant chunk in the top k
    MRR    = mean of 1/rank of the first relevant chunk (0 if none)
             → rewards putting the right chunk *first*, not just somewhere.
    """
    n = len(ranks)
    return {
        "hit@1": sum(1 for x in ranks if x and x <= 1) / n,
        "hit@3": sum(1 for x in ranks if x and x <= 3) / n,
        "hit@5": sum(1 for x in ranks if x and x <= 5) / n,
        "mrr": sum(1 / x for x in ranks if x) / n,
    }


def run_retrieval_eval(items: list[dict], r: HybridRetriever, k: int = 10) -> dict:
    s = r.settings
    variants = {"dense": [], "sparse": [], "hybrid_rrf": [], "hybrid_rerank": []}
    latencies = []
    failures = []

    for item in track(items, description="Retrieval eval...", console=console):
        q, year = item["question"], item.get("year")
        dense = r.dense_search(q, s.fetch_k, year)
        sparse = r.sparse_search(q, s.fetch_k, year)
        fused = reciprocal_rank_fusion([dense, sparse], k=s.rrf_k)
        rrf_ranked = sorted(fused, key=fused.get, reverse=True)

        t0 = time.perf_counter()
        reranked = [c.chunk_id for c in r.search(q, top_k=k, year=year)]
        latencies.append(time.perf_counter() - t0)

        for name, ranked in [
            ("dense", dense[:k]), ("sparse", sparse[:k]),
            ("hybrid_rrf", rrf_ranked[:k]), ("hybrid_rerank", reranked),
        ]:
            variants[name].append(first_relevant_rank(item, ranked, r))

        if variants["hybrid_rerank"][-1] is None:
            failures.append(q)

    results = {name: retrieval_metrics(ranks) for name, ranks in variants.items()}
    results["latency_s"] = {
        "p50": statistics.median(latencies),
        "p95": sorted(latencies)[int(0.95 * (len(latencies) - 1))],
    }
    results["failures"] = failures
    return results


# ============================================================
# GENERATION METRICS (LLM-as-a-judge)
# ============================================================

JUDGE_PROMPT = """\
You are a strict, impartial grader of a university tutoring assistant.
Given a QUESTION, the retrieved SOURCES and the ANSWER, score:

faithfulness (1-5): are syllabus facts in the answer (course codes, credits,
  modules, outcomes, references) supported by the SOURCES? General teaching
  explanations do not count against faithfulness. 5 = fully supported,
  1 = invents syllabus facts.
relevance (1-5): does the answer directly address the question?
  5 = complete and on-topic, 1 = unrelated.

Return ONLY JSON: {"faithfulness": int, "relevance": int, "reason": "one sentence"}"""

_CITATION = re.compile(r"\[S\d+\]")


def judge(llm, question: str, sources: str, answer: str) -> dict:
    raw = llm.chat(
        [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"QUESTION:\n{question}\n\nSOURCES:\n{sources}\n\nANSWER:\n{answer}"},
        ],
        temperature=0.0,
        json_mode=True,
    )
    try:
        data = json.loads(raw)
        return {
            "faithfulness": int(data.get("faithfulness", 0)),
            "relevance": int(data.get("relevance", 0)),
            "reason": str(data.get("reason", "")),
        }
    except (ValueError, TypeError):
        return {"faithfulness": 0, "relevance": 0, "reason": f"unparseable judge output: {raw[:120]}"}


# ============================================================
# COMPLETENESS METRICS (fact recall)
# ============================================================
# Hit@k only asks "was SOME chunk of the right course retrieved?". It scored
# 1.00 while the LLM never saw module 4 or the references of Web Engineering.
# Fact recall asks "did the specific facts a complete answer needs arrive?"

def _norm(text: str) -> str:
    """
    Case/hyphen/space-insensitive form, so 'Zero-trust' == 'zero trust' and
    the PDF's line-break hyphenation 'Diffu- sion' still counts as 'Diffusion'.
    """
    return re.sub(r"[\s\-]+", "", text.lower())


def fact_recall(facts: list[str], text: str) -> tuple[float, list[str]]:
    """Fraction of required facts found in `text`, plus the missing ones."""
    hay = _norm(text)
    missing = [f for f in facts if _norm(f) not in hay]
    return (1 - len(missing) / len(facts)) if facts else 1.0, missing


def run_context_eval(items: list[dict], tutor) -> dict:
    """
    For each case, run the real pipeline UP TO the prompt (rewrite → retrieve
    → assemble sources) and check what the LLM *would* see:

        context_fact_recall   required facts present in the sources
        course_hit            a source is from the expected course
        query_unchanged       (new-topic cases) the rewriter left it alone

    Single-turn cases need no LLM. Cases with "history" call the LLM only
    for the short query rewrite.
    """
    from duk_tutor.tutor import format_sources

    rows = []
    for item in track(items, description="Context eval...", console=console):
        search_query, chunks, _, timings = tutor.prepare(
            item["question"], item.get("history", []), item.get("year")
        )
        context = format_sources(chunks)
        recall, missing = fact_recall(item.get("must_include", []), context)
        row = {
            "id": item.get("id", item["question"][:30]),
            "type": item.get("type", ""),
            "search_query": search_query,
            "context_fact_recall": recall,
            "missing": missing,
            "sources": [f"{c.label} p{c.metadata.get('part')}" for c in chunks],
            "context_chars": len(context),
            "has_facts": bool(item.get("must_include")),
        }
        if item.get("expected_course"):
            exp = item["expected_course"].lower()
            row["course_hit"] = any(exp in c.metadata.get("course_title", "").lower() for c in chunks)
        if item.get("expect_query_unchanged"):
            row["query_unchanged"] = search_query == item["question"]
        rows.append(row)

    scored = [r for r in rows if r["has_facts"]]
    return {
        "context_fact_recall": statistics.mean(r["context_fact_recall"] for r in scored) if scored else None,
        "complete_context_rate": sum(r["context_fact_recall"] == 1.0 for r in scored) / len(scored) if scored else None,
        "course_hit_rate": statistics.mean(r["course_hit"] for r in rows if "course_hit" in r),
        "rows": rows,
    }


def print_context(c: dict) -> None:
    table = Table(title="Context completeness: what the LLM would actually see")
    table.add_column("Case", max_width=26)
    table.add_column("Searched for", max_width=40)
    table.add_column("Fact recall", justify="right")
    table.add_column("Missing", style="yellow", max_width=40)
    for r in c["rows"]:
        recall = f"{r['context_fact_recall']:.2f}"
        if "query_unchanged" in r:
            recall = "unchanged ✓" if r["query_unchanged"] else "REWRITTEN ✗"
        table.add_row(r["id"], r["search_query"], recall, ", ".join(r["missing"]))
    console.print(table)
    console.print(
        f"Context fact recall {c['context_fact_recall']:.2f} · "
        f"complete-context rate {c['complete_context_rate']:.0%} · course hit {c['course_hit_rate']:.0%}"
    )


# ============================================================
# GENERATION EVAL
# ============================================================

def run_generation_eval(items: list[dict], retriever: HybridRetriever, judge_model: str | None) -> dict:
    from duk_tutor.llm import LLM
    from duk_tutor.tutor import Tutor, format_sources

    settings = retriever.settings
    tutor = Tutor(settings, retriever=retriever)
    judge_llm = LLM(settings)
    if judge_model:
        judge_llm.model = judge_model   # a different (ideally stronger) model avoids self-grading bias

    rows = []
    for item in track(items, description="Generation eval...", console=console):
        q = item["question"]
        # Use prepare() + stream() directly so the judge sees EXACTLY the
        # sources the tutor used (re-searching could return different ones).
        search_query, chunks, messages, timings = tutor.prepare(q, item.get("history", []), item.get("year"))
        t0, first, parts = time.perf_counter(), None, []
        for piece in tutor.llm.stream(messages):
            first = first or time.perf_counter() - t0
            parts.append(piece)
        answer = "".join(parts)
        timings["first_token_s"] = round(first or 0.0, 3)
        timings["generate_s"] = round(time.perf_counter() - t0, 3)
        verdict = judge(judge_llm, q, format_sources(chunks), answer)
        recall, missing = fact_recall(item.get("must_include", []), answer)
        rows.append({
            "question": q,
            "answer": answer,
            "cited": bool(_CITATION.search(answer)),
            "answer_fact_recall": recall if item.get("must_include") else None,
            "answer_missing": missing,
            **verdict,
            **timings,
        })

    def mean(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return statistics.mean(values) if values else None

    return {
        "answer_fact_recall": mean("answer_fact_recall"),
        "judge_model": judge_llm.model,
        "answer_model": tutor.llm.model,
        "faithfulness": mean("faithfulness"),
        "relevance": mean("relevance"),
        "citation_rate": sum(r["cited"] for r in rows) / len(rows),
        "first_token_p50_s": statistics.median(r["first_token_s"] for r in rows),
        "total_p50_s": statistics.median(r["generate_s"] + r["retrieve_s"] + r["condense_s"] for r in rows),
        "rows": rows,
    }


# ============================================================
# REPORTING
# ============================================================

def print_retrieval(results: dict) -> None:
    table = Table(title="Retrieval ablation (higher is better)")
    for col in ("variant", "Hit@1", "Hit@3", "Hit@5", "MRR"):
        table.add_column(col, justify="right" if col != "variant" else "left")
    for name in ("dense", "sparse", "hybrid_rrf", "hybrid_rerank"):
        m = results[name]
        table.add_row(name, *(f"{m[k]:.2f}" for k in ("hit@1", "hit@3", "hit@5", "mrr")))
    console.print(table)
    lat = results["latency_s"]
    console.print(f"Full retrieval latency: p50 {lat['p50']*1000:.0f} ms · p95 {lat['p95']*1000:.0f} ms")
    if results["failures"]:
        console.print(f"[yellow]Missed (not in top 10):[/yellow] {len(results['failures'])}")
        for q in results["failures"][:10]:
            console.print(f"  • {q}")


def print_generation(g: dict) -> None:
    table = Table(title=f"Generation · answers by {g['answer_model']} · judged by {g['judge_model']}")
    table.add_column("Question", max_width=45)
    table.add_column("Faith.", justify="center")
    table.add_column("Relev.", justify="center")
    table.add_column("Cited", justify="center")
    table.add_column("Reason", style="dim", max_width=50)
    for r in g["rows"]:
        table.add_row(r["question"], str(r["faithfulness"]), str(r["relevance"]), "✓" if r["cited"] else "✗", r["reason"])
    console.print(table)
    if g["answer_fact_recall"] is not None:
        console.print(f"Answer fact recall {g['answer_fact_recall']:.2f}")
    console.print(
        f"Faithfulness {g['faithfulness']:.2f}/5 · Relevance {g['relevance']:.2f}/5 · "
        f"Citation rate {g['citation_rate']:.0%} · first token p50 {g['first_token_p50_s']:.1f}s · "
        f"total p50 {g['total_p50_s']:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the DUK Tutor")
    parser.add_argument("--dataset", type=Path, default=EVAL_DIR / "golden_set.jsonl")
    parser.add_argument("--generate", action="store_true", help="also evaluate generated answers")
    parser.add_argument("--judge-model", default=None, help="Ollama model used as judge")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--completeness", action="store_true",
                        help="use evals/completeness_set.jsonl and measure context fact recall")
    args = parser.parse_args()
    if args.completeness and args.dataset == EVAL_DIR / "golden_set.jsonl":
        args.dataset = EVAL_DIR / "completeness_set.jsonl"

    items = load_dataset(args.dataset)[: args.limit]
    # multi-turn cases depend on history, so they are scored only by the context eval
    retrieval_items = [i for i in items if (i.get("expected_course") or i.get("chunk_id")) and not i.get("history")]
    console.print(f"Loaded {len(items)} questions from {args.dataset}")

    settings = get_settings()
    retriever = HybridRetriever(settings)
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(args.dataset),
        "embedding_model": settings.embedding_model,
        "retrieval": run_retrieval_eval(retrieval_items, retriever),
    }
    print_retrieval(report["retrieval"])

    if args.completeness:
        from duk_tutor.tutor import Tutor
        report["context"] = run_context_eval(items, Tutor(settings, retriever=retriever))
        print_context(report["context"])

    if args.generate:
        report["generation"] = run_generation_eval(items, retriever, args.judge_model)
        print_generation(report["generation"])

    REPORT_DIR.mkdir(exist_ok=True)
    out = REPORT_DIR / f"report_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\nReport saved → {out}")


if __name__ == "__main__":
    main()
