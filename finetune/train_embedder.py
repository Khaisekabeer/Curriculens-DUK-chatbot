"""
Step 2a: fine-tune the EMBEDDING model (bi-encoder) on our synthetic pairs.

Idea: contrastive learning with MultipleNegativesRankingLoss (MNRL)
    A batch holds B pairs (q1,c1) ... (qB,cB). For q1, chunk c1 is the
    positive and c2..cB are "in-batch negatives". The loss is a softmax
    cross-entropy over the similarity row  sim(q1, c1..cB): push sim(q1,c1)
    up, everything else down. Bigger batches → more negatives → better signal.

We measure retrieval quality (MRR@10, Recall@k) on the held-out TEST courses
BEFORE and AFTER training, so you can see whether fine-tuning helped.

Runs on CPU (≈33M parameters); a GPU just makes it faster.

Usage
    python -m finetune.train_embedder --epochs 2 --batch-size 16
Then
    set DUK_EMBEDDING_MODEL=models/duk-embedder   and re-run ingestion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers

from duk_tutor.config import get_settings

DATA = Path("data/finetune")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_evaluator(test_rows, chunks, prefix) -> InformationRetrievalEvaluator:
    corpus = {c["id"]: c["text"] for c in chunks}
    queries = {f"q{i}": prefix + r["question"] for i, r in enumerate(test_rows)}
    relevant = {f"q{i}": {r["chunk_id"]} for i, r in enumerate(test_rows)}
    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant,
        name="duk-test",
        mrr_at_k=[10],
        accuracy_at_k=[1, 5, 10],
        precision_recall_at_k=[5, 10],
        show_progress_bar=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="base model (default: DUK_EMBEDDING_MODEL)")
    ap.add_argument("--output", default="models/duk-embedder")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    settings = get_settings()
    base = args.base or settings.embedding_model
    prefix = settings.query_instruction

    train_rows = read_jsonl(DATA / "train.jsonl")
    test_rows = read_jsonl(DATA / "test.jsonl")
    chunks = read_jsonl(settings.data_dir / "chunks.jsonl")
    chunk_text = {c["id"]: c["text"] for c in chunks}

    # Column order matters for MNRL: (anchor, positive)
    train_ds = Dataset.from_dict({
        "anchor": [prefix + r["question"] for r in train_rows],
        "positive": [chunk_text[r["chunk_id"]] for r in train_rows],
    })
    print(f"train pairs: {len(train_ds)} · test queries: {len(test_rows)} · corpus: {len(chunks)}")

    model = SentenceTransformer(base)
    model.max_seq_length = 384                  # our chunks are ~350 tokens
    evaluator = build_evaluator(test_rows, chunks, prefix)

    print("\n=== BEFORE fine-tuning ===")
    before = evaluator(model)
    print({k: round(v, 4) for k, v in before.items() if "mrr" in k or "accuracy" in k})

    training_args = SentenceTransformerTrainingArguments(
        output_dir="models/_embedder_checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        # Several questions share one chunk. If two of them land in the same
        # batch, one chunk is a "negative" for its own question — a false
        # negative. NO_DUPLICATES prevents that.
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        loss=losses.MultipleNegativesRankingLoss(model),
        evaluator=evaluator,
    )
    trainer.train()

    print("\n=== AFTER fine-tuning ===")
    after = evaluator(model)
    for key in sorted(after):
        if "mrr" in key or "accuracy" in key:
            print(f"{key:40s} {before.get(key, 0):.4f} → {after[key]:.4f}")

    model.save(args.output)
    Path(args.output, "eval_before_after.json").write_text(
        json.dumps({"before": before, "after": after}, indent=2), encoding="utf-8"
    )
    print(f"\nSaved → {args.output}")
    print(f"Next: set DUK_EMBEDDING_MODEL={args.output} and run  python -m duk_tutor.ingest")


if __name__ == "__main__":
    main()
