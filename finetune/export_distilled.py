"""
Export verified Teacher (Gemini) turns from SQLite into RAFT & ChatML training sets
for fine-tuning the local quantized Student LLM (`finetune/train_llm_qlora.py`).

Outputs:
    data/finetune/distilled_qa.jsonl      RAFT schema: {question, answer, chunk_id, ...}
    data/finetune/distilled_chatml.jsonl  Direct SFT ChatML: {messages: [system, user, assistant]}
    data/finetune/hard_negatives.jsonl    Failed / thumbs-downed turns for error analysis & DPO

Usage:
    python -m finetune.export_distilled
    python -m finetune.export_distilled --min-score 0.80
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from duk_tutor.cache import normalize_query
from duk_tutor.config import get_settings
from duk_tutor.db import ChatStore
from duk_tutor.tutor import SYSTEM_PROMPT


def export_distilled(
    db_path: Path | str | None = None,
    out_dir: Path = Path("data/finetune"),
    min_score: float = 0.78,
) -> dict:
    settings = get_settings()
    store = ChatStore(db_path or settings.db_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = store.list_distillation_examples(approved_only=False, limit=10_000)

    qa_path = out_dir / "distilled_qa.jsonl"
    chatml_path = out_dir / "distilled_chatml.jsonl"
    neg_path = out_dir / "hard_negatives.jsonl"

    seen_queries: set[str] = set()
    n_gold = 0
    n_neg = 0

    with (
        open(qa_path, "w", encoding="utf-8") as f_qa,
        open(chatml_path, "w", encoding="utf-8") as f_chat,
        open(neg_path, "w", encoding="utf-8") as f_neg,
    ):
        for r in rows:
            if not r["approved"] or r["verify_score"] < min_score or r["user_feedback"] == -1:
                f_neg.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_neg += 1
                continue

            norm_q = normalize_query(r["query"])
            if norm_q in seen_queries:
                continue
            seen_queries.add(norm_q)

            # 1. RAFT format compatible with finetune/train_llm_qlora.py
            qa_row = {
                "question": r["query"],
                "answer": r["answer"],
                "chunk_id": r["gold_chunk_id"],
                "verify_score": r["verify_score"],
                "teacher_model": r["model_name"],
            }
            f_qa.write(json.dumps(qa_row, ensure_ascii=False) + "\n")

            # 2. Direct ChatML SFT format (ready for TRL SFTTrainer / Unsloth)
            src_lines = []
            for s in r.get("sources") or []:
                src_lines.append(f"[{s.get('id', 'S1')}] {s.get('label', '')}\n{s.get('preview', '')}")
            user_prompt = (
                f"SOURCES:\n" + "\n\n".join(src_lines) + f"\n\n---\nSTUDENT: {r['query']}"
                if src_lines
                else r["query"]
            )
            chat_row = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": r["answer"]},
                ],
                "verify_score": r["verify_score"],
                "teacher_model": r["model_name"],
            }
            f_chat.write(json.dumps(chat_row, ensure_ascii=False) + "\n")
            n_gold += 1

    return {
        "gold_exported": n_gold,
        "hard_negatives": n_neg,
        "qa_path": str(qa_path),
        "chatml_path": str(chatml_path),
        "neg_path": str(neg_path),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export verified Teacher turns for Student QLoRA training")
    ap.add_argument("--db", type=str, default=None, help="Path to curriculens.db")
    ap.add_argument("--out", type=Path, default=Path("data/finetune"))
    ap.add_argument("--min-score", type=float, default=0.78)
    args = ap.parse_args()
    summary = export_distilled(args.db, args.out, args.min_score)
    print(json.dumps(summary, indent=2))
