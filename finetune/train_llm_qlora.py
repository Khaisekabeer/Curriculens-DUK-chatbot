"""
Step 2b: fine-tune the LLM with QLoRA so it behaves like a good RAG tutor.

What we teach (behaviour, not facts — facts come from retrieval):
    • find the relevant source among distractors and cite it as [S#]
    • say "I could not find this in the syllabus" when no source answers
    • answer in the tutor's style and format

Training example format (RAFT: Retrieval-Augmented Fine-Tuning)
    system : the same SYSTEM_PROMPT the app uses
    user   : SOURCES [S1..S3] (1 gold chunk + 2 random distractors, shuffled)
             + the question
    assistant: the grounded answer + citation of the gold source
    ~15% of examples have NO gold chunk → the target answer is a refusal.

Hardware
    Needs an NVIDIA GPU with CUDA PyTorch.
    • GTX 1650 (4 GB): 1B model, seq 1536, batch 1 × grad-accum 8   (works, slow)
    • Colab T4 (16 GB, free): 1B or 3B model comfortably
    Turing GPUs (GTX 16xx, T4) have no bf16 → we use fp16.

Usage
    python -m finetune.train_llm_qlora --base unsloth/Llama-3.2-1B-Instruct
    python -m finetune.export_to_ollama        # then use it in the app
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

DATA = Path("data/finetune")
REFUSAL = (
    "I could not find this in the DUK syllabus documents I have access to. "
    "Could you tell me the course name, programme or syllabus year so I can search again?"
)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_examples(rows, chunks, n_distractors=2, refusal_rate=0.15, seed=42):
    """Turn (question, answer, chunk_id) rows into chat-format RAFT examples."""
    from duk_tutor.tutor import SYSTEM_PROMPT

    rng = random.Random(seed)
    by_id = {c["id"]: c for c in chunks}
    pool = [c for c in chunks if c["metadata"]["course_title"]]
    examples = []

    for r in rows:
        gold = by_id[r["chunk_id"]]
        distractors = [c for c in rng.sample(pool, n_distractors + 3)
                       if c["metadata"]["course_title"] != gold["metadata"]["course_title"]][:n_distractors]
        refuse = rng.random() < refusal_rate

        docs = distractors + ([] if refuse else [gold])
        rng.shuffle(docs)
        sources = "\n\n".join(f"[S{i}] {d['text']}" for i, d in enumerate(docs, 1))

        if refuse:
            target = REFUSAL
        else:
            gold_idx = docs.index(gold) + 1
            target = f"{r['answer']} [S{gold_idx}]"

        examples.append({
            # "prompt"/"completion" format → TRL computes the loss ONLY on the
            # completion tokens. We don't want to train the model to
            # reproduce the sources, just to answer from them.
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"SOURCES (excerpts from DUK syllabus PDFs):\n\n{sources}\n\n---\nSTUDENT: {r['question']}"},
            ],
            "completion": [{"role": "assistant", "content": target}],
        })
    return examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="unsloth/Llama-3.2-1B-Instruct",
                    help="HF model id. Must match the Ollama base used in export (llama3.2:1b).")
    ap.add_argument("--output", default="models/duk-llama-lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=-1, help="e.g. 5 for a smoke test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--distilled", action="store_true",
                    help="Include verified live Teacher turns from data/finetune/distilled_qa.jsonl")
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        sys.exit(
            "No CUDA GPU visible to PyTorch.\n"
            "  • Your PyTorch may be the CPU build. Install the CUDA build:\n"
            "      pip install torch --index-url https://download.pytorch.org/whl/cu121\n"
            "  • Or run this script on Google Colab (free T4 GPU). See docs/06-fine-tuning.md"
        )

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    from duk_tutor.config import get_settings

    settings = get_settings()
    chunks = read_jsonl(settings.data_dir / "chunks.jsonl")
    train_rows = read_jsonl(DATA / "train.jsonl") if (DATA / "train.jsonl").exists() else []
    if args.distilled and (DATA / "distilled_qa.jsonl").exists():
        distilled = [r for r in read_jsonl(DATA / "distilled_qa.jsonl") if r.get("chunk_id")]
        print(f"Loaded {len(distilled)} verified Teacher distillation examples")
        train_rows = distilled + train_rows
    if not train_rows:
        sys.exit("No training data found. Run finetune/generate_dataset.py or finetune/export_distilled.py first.")
    train_rows = train_rows[: args.limit]
    test_rows = read_jsonl(DATA / "test.jsonl")[:100] if (DATA / "test.jsonl").exists() else train_rows[:20]
    train_ds = Dataset.from_list(build_examples(train_rows, chunks))
    eval_ds = Dataset.from_list(build_examples(test_rows, chunks, seed=7))
    print(f"train examples: {len(train_ds)} · eval examples: {len(eval_ds)}")

    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    # ---- Q: load the frozen base model in 4-bit NF4 ----
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",          # "NormalFloat4": bins tuned for normally-distributed weights
        bnb_4bit_use_double_quant=True,     # also quantize the quantization constants (~0.4 bit/param saved)
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=quant, device_map="auto", torch_dtype=compute_dtype
    )

    # ---- LoRA: small trainable low-rank adapters on every linear layer ----
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,           # scaling = alpha / r = 2
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    config = SFTConfig(
        output_dir="models/_llm_checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,   # effective batch = 1 × 8
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_length=args.max_length,
        gradient_checkpointing=True,        # recompute activations → much less VRAM
        optim="paged_adamw_8bit",           # 8-bit optimizer states, paged to CPU if needed
        fp16=not bf16,
        bf16=bf16,
        logging_steps=10,
        eval_strategy="epoch" if args.max_steps < 0 else "no",
        save_strategy="no",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()

    trainer.model.save_pretrained(args.output)      # saves ONLY the adapter (~20-50 MB)
    tokenizer.save_pretrained(args.output)
    Path(args.output, "base_model.txt").write_text(args.base, encoding="utf-8")
    print(f"\nAdapter saved → {args.output}")
    print("Next: python -m finetune.export_to_ollama")


if __name__ == "__main__":
    main()
