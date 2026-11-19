# 05 · Evaluation — how do we *know* it got better?

Code: [evals/evaluate.py](../evals/evaluate.py) · data: [evals/golden_set.jsonl](../evals/golden_set.jsonl)

> Without evaluation, every "improvement" is an opinion.

## 1. Why v1's 5.00/5 meant little

v1's eval had three classic flaws:

1. **Tiny sample:** 5 questions. One lucky answer is 20% of the score.
2. **Self-grading:** llama3.2 judged llama3.2's own answers. LLM judges are known to
   prefer their own outputs (*self-preference bias*) and to be lenient.
3. **Only the end result:** if an answer is bad, you can't tell whether
   *retrieval* or *generation* failed.

v2 fixes all three: 50 questions, an optional separate judge model, and two eval levels.

## 2. Level 1: retrieval metrics (objective, fast, no LLM)

Each golden question names the course that *should* be retrieved:

```json
{"question": "Which course teaches CRUD operations with Django and REST APIs?",
 "expected_course": "Web Engineering", "type": "topic"}
```

For each question, find the **rank** of the first chunk whose `course_title`
matches. Then:

| Metric | Formula | Meaning |
|---|---|---|
| **Hit@k** | fraction of questions with a relevant chunk in the top k | "Was it found at all?" |
| **MRR** | mean of `1/rank` (0 if not found in top 10) | "Was it found *near the top*?" Rank 1 → 1.0, rank 2 → 0.5, rank 5 → 0.2 |

Hit@6 matters most for us (6 chunks go into the prompt). MRR matters because LLMs
pay most attention to the first sources ("lost in the middle" effect).

### Question types
The golden set mixes types on purpose, because each one tests a different weakness:

| type | example | stresses |
|---|---|---|
| `title` | "Course outcomes for Computational Neuroscience" | easy baseline |
| `topic` | "Which course models neurons using cable theory?" | semantic (dense) retrieval |
| `code` | "What is course M4220252 about?" | exact match (BM25) |
| `paraphrase` | "the course on model deployment, CNNs and MLOps pipelines" | robustness |
| `teaching`, `out_of_scope` | "Teach me CSS selectors", "What is the fee structure?" | generation behaviour only |

### Ablation study
An **ablation** removes one component at a time to measure its contribution. We
evaluate four variants on the same questions:

```
dense          only the embedder
sparse         only BM25
hybrid_rrf     both, fused with RRF
hybrid_rerank  both + cross-encoder   ← what the app uses
```

## 3. Level 2: generation metrics (LLM-as-a-judge)

`python evaluate.py --generate` runs the full tutor and asks a judge LLM to score:

- **Faithfulness (1–5)**: are the *syllabus facts* in the answer supported by the sources?
- **Relevance (1–5)**: does it answer the question?

Plus metrics computed directly in code, which are cheap and can't be fooled:
- **Citation rate**: % of answers containing `[S#]`
- **Latency**: time-to-first-token p50 and total time p50

Judge best practices used here:
- `temperature=0` and JSON mode, for repeatable, parseable verdicts
- a clear rubric with anchors ("5 = …, 1 = …")
- the rubric explicitly says teaching explanations don't count against faithfulness
- `--judge-model` lets you use a *different, stronger* model than the one answering

## 4. Percentiles, not averages, for latency

`p50` (median) = typical experience; `p95` = the slow tail that 1 in 20 users hits.
An average hides the tail: nine 1-second requests and one 30-second request give an
average of 3.9 s, which describes nobody's actual experience.

## 5. Results

Reports are saved as JSON in `evals/reports/`. Numbers measured on this laptop:

<!-- RESULTS:START -->
**Retrieval ablation, 46 golden questions, final index (1,544 chunks), `rerank_k = 12`**

| variant | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| dense (BGE) | 0.91 | 0.98 | 0.98 | 0.94 |
| sparse (BM25) | 0.78 | 0.91 | 0.98 | 0.86 |
| hybrid RRF | 0.89 | 0.96 | 0.98 | 0.93 |
| **hybrid + cross-encoder** | **1.00** | **1.00** | **1.00** | **1.00** |

Full retrieval latency (CPU): **p50 1.12 s · p95 1.43 s**.

**How the eval changed decisions during the build:**

| Experiment | Result | Decision |
|---|---|---|
| `rerank_k` 30 → 12 | MRR 1.00 → 1.00, p50 **3.0 s → 1.1 s** | keep 12 (2.7× faster, same quality) |
| section-level dedup (2,006 → 1,544 chunks) | dense Hit@1 0.87 → 0.91, sparse 0.74 → 0.78 (Hit@5 0.91 → 0.98) | keep; it also stops the top 6 being copies of one chunk |

**Reading these numbers honestly:**
- A perfect 1.00 means the golden set is now *too easy* to show further gains. The next
  step is harder questions: the synthetic chunk-level set (`--dataset data/finetune/test.jsonl`)
  and real student questions from `data/chat_logs/`.
- Hit@k does not measure **diversity**. Before section dedup, a query could get 6
  copies of the same Web Engineering chunk and still score Hit@1 = 1. We checked
  diversity by looking at the actual sources. *Every metric is blind to something.*
- Generation metrics (`--generate`) need Ollama to load the LLM; see the RAM note in chapter 08.
**Update 2026-10-23: completeness metrics.** A user found that answers contained only half
of the Web Engineering syllabus while Hit@1 was 1.00. Hit@k measures *finding*, not
*completeness*, so we added **context fact recall** and **answer fact recall**
(`evals/completeness_set.jsonl`, `python evaluate.py --completeness`):

| configuration | context fact recall | complete-context rate |
|---|---|---|
| chunks only | 0.76 | 40% |
| + small-to-big sections | **1.00** | **100%** |

Retrieval after the structural fixes (credits header, module markers): hybrid+rerank
Hit@1 0.96 · Hit@5 1.00 · MRR 0.97. Full walkthrough: [00-how-it-works.md](00-how-it-works.md).
<!-- RESULTS:END -->

## 6. The synthetic test set

After `python -m finetune.generate_dataset` you also get `data/finetune/test.jsonl`:
LLM-generated questions whose *exact* source chunk is known. Run
`python evaluate.py --dataset data/finetune/test.jsonl` for a larger, stricter
(chunk-level) retrieval benchmark. It is split **by course** from the training
data, so fine-tuned models are tested on courses they never saw.

## 7. How to use evals in practice

1. Run the eval → save the baseline report.
2. Change ONE thing (chunk size, model, prompt, k).
3. Re-run → compare. Keep the change only if the metrics improve.
4. Add every real failure you see in `data/chat_logs/` to the golden set
   (this is called **regression testing**: a fixed bug must stay fixed).

## Exercises
1. Write 10 more golden questions about courses you know. Do they pass?
2. Run with `--judge-model llama3.2:1b` and compare scores with the 3B judge. How consistent are judges?
3. Read the `failures` list in a report. For each, is it a data, retrieval, or labelling problem?
