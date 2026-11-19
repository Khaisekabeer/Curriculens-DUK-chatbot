# 06 · Fine-tuning — teaching the models our domain

Code: [finetune/](../finetune/)

## 1. RAG vs fine-tuning: what each is for

A very common misconception: "fine-tune the LLM on the syllabus so it *knows* it."

| Want the model to… | Use | Why |
|---|---|---|
| know **facts** (codes, modules, credits) | **RAG** | facts change yearly; RAG updates by re-indexing; fine-tuned facts get hallucinated with confidence |
| **behave** a certain way (cite, refuse, format, tutor style) | **fine-tuning** | behaviour is stable and is hard to enforce with prompts alone on a small model |
| **retrieve** better on domain vocabulary | **embedder fine-tuning** | general embedders don't know that "CO1" or "M4220252" or "DACE" matter |

So we fine-tune **two** models, for two different reasons, and keep RAG for facts.

```
            ┌── generate_dataset.py ──► data/finetune/{train,test}.jsonl
chunks ─────┤
            ├── train_embedder.py  ──► models/duk-embedder   (retrieval ↑)
            └── train_llm_qlora.py ──► models/duk-llama-lora ──► export_to_ollama.py ──► "duk-tutor"
```

---

## 2. Step 1: synthetic training data

We have no human-written questions, so the local LLM writes them.
[generate_dataset.py](../finetune/generate_dataset.py) sends each course chunk with:

> Write 3 different questions a student might ask that this excerpt answers…
> answers must use ONLY facts from the excerpt. Return JSON.

Output rows: `{question, answer, chunk_id, course_title, years}`.

Important details:
- **Mixed question styles** (direct, topic-only, detail) → a more robust model.
- **Quality filter**: drop very short or empty pairs.
- **Resumable**: each finished chunk is appended immediately; re-running skips it.
- **Split by course, not by row.** If questions about the same chunk appear in both
  train and test, the model is tested on what it memorised, which inflates scores
  (*data leakage*). `split()` puts whole courses into the test set.

```bash
python -m finetune.generate_dataset --limit 20      # try it: ~5 min
python -m finetune.generate_dataset                 # all 1,366 course chunks: several hours on this laptop
```
Tip: leave it running overnight. If it stops, run it again and it resumes.

---

## 3. Step 2a: fine-tuning the embedder (works on CPU)

[train_embedder.py](../finetune/train_embedder.py)

### Contrastive learning with MultipleNegativesRankingLoss
Training data = `(question, correct_chunk)` pairs. In a batch of B pairs, build
the B×B similarity matrix:

```
              c1     c2     c3     c4
     q1  [  0.82   0.10   0.05   0.31 ]   ← want the diagonal high,
     q2  [  0.12   0.77   0.40   0.02 ]     everything else low
     q3  [  ...                       ]
```

Loss = cross-entropy where the "correct class" for row i is column i. Every other
chunk in the batch is a free **negative example** ("in-batch negatives"), so no
labelled negatives are needed. Bigger batch → more negatives → stronger signal.

`BatchSamplers.NO_DUPLICATES`: we have 3 questions per chunk. If two of them landed
in one batch, the same chunk would be both the positive and a "negative", i.e. a
**false negative** that teaches the wrong thing. The sampler prevents that.

Hyper-parameters: `lr = 2e-5` (small; we nudge a pre-trained model and don't
overwrite it), `epochs = 2`, `warmup_ratio = 0.1` (ramp the learning rate up
gently at the start to avoid destroying pre-trained weights).

### Before/after measurement
The script runs `InformationRetrievalEvaluator` on the **held-out test courses**
*before* and *after* training, printing MRR@10 and Accuracy@k. Keep the new model only
if those numbers go up.

```bash
python -m finetune.train_embedder --epochs 2 --batch-size 16
# then switch the app to it (vectors MUST be rebuilt with the new model):
set DUK_EMBEDDING_MODEL=models/duk-embedder        # PowerShell: $env:DUK_EMBEDDING_MODEL="models/duk-embedder"
python ingest.py
python evaluate.py
```
The retriever refuses to start if the index was built with a different embedder
than the one configured, because mixing vector spaces silently returns garbage.

---

## 4. Step 2b: fine-tuning the LLM with QLoRA

[train_llm_qlora.py](../finetune/train_llm_qlora.py)

### Why not "normal" fine-tuning?
Full fine-tuning of a 1B model in fp16 needs weights (2 GB) + gradients (2 GB) +
Adam optimizer states (8 GB) + activations, roughly **14 GB+ VRAM**. You have 4 GB.

### LoRA: Low-Rank Adaptation
Freeze the original weight matrix W (d×d, e.g. 2048×2048 = 4.2 M numbers). Learn a
small update in factored form:

```
W' = W + (α/r) · B · A          A: r×d,  B: d×r,  r = 16
trainable numbers per matrix: 2·d·r = 65,536 instead of 4.2 M   (~1.6%)
```

The idea is that the *change* needed for a new task has low "intrinsic rank", so a
rank-16 update captures most of it. B starts at zero, so training begins exactly
at the original model. We put adapters on all attention projections
(`q,k,v,o_proj`) and MLP layers (`gate,up,down_proj`).

### QLoRA = 4-bit base + LoRA
- The frozen base is loaded in **4-bit NF4** ("NormalFloat4": 16 quantization levels
  placed where normally-distributed weights are densest) → 1B model ≈ 0.7 GB.
- **Double quantization**: the per-block scaling constants are themselves quantized.
- Computation happens in fp16 (the GTX 1650 / T4 are *Turing* GPUs with no bf16; the script detects this).
- **Gradient checkpointing**: don't store all activations; recompute them in the
  backward pass. About 30% slower, but much less VRAM.
- **paged_adamw_8bit**: 8-bit optimizer states that can page to CPU RAM.
- Batch size 1 × **gradient accumulation** 8: accumulate gradients over 8 steps,
  then update. Mathematically ≈ batch size 8, but with the memory cost of 1.

### RAFT-style data: train the *RAG behaviour*
`build_examples()` turns each Q&A row into a chat example that looks exactly like
what the app sends at inference time:

```
system:    SYSTEM_PROMPT (same as the app)
user:      SOURCES [S1] distractor  [S2] GOLD chunk  [S3] distractor   (shuffled)
           STUDENT: <question>
assistant: <grounded answer> [S2]
```

- **Distractors** teach the model to find the relevant source among irrelevant ones.
- **15% of examples contain no gold chunk**, and the target is the refusal
  "I could not find this in the DUK syllabus…". This directly trains against the
  hallucinations we saw.
- **Completion-only loss**: the data uses TRL's `prompt`/`completion` format, so the
  loss is computed only on the assistant's tokens. We don't want to train the model to
  reproduce the sources, only to answer from them.

This is the idea behind **RAFT** (Retrieval-Augmented Fine-Tuning, Berkeley 2024).

### Running it

**Option A: your GTX 1650 (4 GB)** with a 1B model:
```bash
# 1. install CUDA PyTorch (your current torch is the CPU build!)
pip install torch --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"      # must print True
pip install -r requirements-finetune.txt

# 2. smoke test (5 steps) — catches errors in 2 minutes instead of 2 hours
python -m finetune.train_llm_qlora --max-steps 5 --limit 50

# 3. real run (~1-3 h depending on dataset size)
python -m finetune.train_llm_qlora --base unsloth/Llama-3.2-1B-Instruct
```
Close Ollama while training (`ollama stop llama3.2`): it also uses the GPU.

**Option B: Google Colab (free T4, 16 GB)**, recommended for the 3B model:
1. Zip the project *without* `data/vectordb` and upload it, or push it to GitHub and `git clone` it.
2. In a Colab notebook (Runtime → Change runtime type → T4 GPU):
   ```
   !pip install -q -r requirements-finetune.txt
   !python -m finetune.train_llm_qlora --base unsloth/Llama-3.2-3B-Instruct --max-length 2048
   !zip -r adapter.zip models/duk-llama-lora
   ```
3. Download `adapter.zip`, unzip into `models/`, then export with `--base llama3.2:3b`.

We use the `unsloth/…` copies of Llama 3.2 because Meta's official repos require
accepting a licence on Hugging Face (they're identical weights).

---

## 5. Step 3: serve the fine-tuned model with Ollama

[export_to_ollama.py](../finetune/export_to_ollama.py) writes a **Modelfile**:

```
FROM llama3.2:1b        # MUST be the same base the adapter was trained on
ADAPTER .               # folder containing adapter_model.safetensors
PARAMETER temperature 0.3
PARAMETER num_ctx 4096
```
and runs `ollama create duk-tutor -f Modelfile`. Then:
```bash
set DUK_LLM_MODEL=duk-tutor
python evaluate.py --generate --judge-model llama3.2:3b     # compare with the base model's report
```

Alternative path (more control): merge the adapter into the base
(`model.merge_and_unload()`), convert to GGUF with llama.cpp's
`convert_hf_to_gguf.py`, quantize to Q4_K_M, and `FROM ./duk-tutor.gguf`.

---

## 6. Did fine-tuning help? Only the eval can say

| Compare | Command |
|---|---|
| Embedder base vs fine-tuned | numbers printed by `train_embedder.py`; then `evaluate.py` after re-ingesting |
| LLM base vs fine-tuned | `evaluate.py --generate` with `DUK_LLM_MODEL=llama3.2:1b` vs `duk-tutor` |

Watch especially: **citation rate**, **faithfulness**, and the `out_of_scope` rows (does it refuse?).

## 7. Pitfalls

| Pitfall | Symptom | Fix |
|---|---|---|
| Training on test data | great test scores, bad real use | split by course (done) |
| Synthetic data too uniform | model overfits one question style | mix styles; raise temperature to 0.7 (done) |
| Learning rate too high | loss explodes / model babbles | 2e-4 is standard for LoRA; lower to 1e-4 if unstable |
| Too many epochs | eval loss rises while train loss falls (**overfitting**) | 1–3 epochs; watch eval loss |
| Base mismatch at export | gibberish output | adapter base == Ollama `FROM` model |
| New embedder, old index | nonsense retrieval | always re-ingest (the retriever checks this) |
