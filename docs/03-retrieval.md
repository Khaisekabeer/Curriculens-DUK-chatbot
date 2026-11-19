# 03 · Retrieval — finding the right 6 chunks out of 1,544

Code: [duk_tutor/retriever.py](../duk_tutor/retriever.py)

If retrieval brings back the wrong chunks, even a perfect LLM gives a wrong answer.
That is why we use **three** retrieval techniques stacked together.

---

## 1. From text to numbers: tokens and embeddings

Neural networks only process numbers.

1. **Tokenization:** text → sub-word pieces → integer ids.
   `"Engineering"` → `["engineer", "##ing"]` → `[3992, 2075]` (WordPiece, used by BERT models).
2. Each id looks up a learned vector (the *embedding table*).
3. A **Transformer** mixes these vectors using **self-attention**: each token's
   vector is updated with a weighted average of all the other tokens' vectors, where the
   weights come from how relevant they are to each other (`softmax(QKᵀ/√d)·V`). After 6–12
   layers, every token vector "knows" its context: "bank" in "river bank" differs from "bank loan".

## 2. Encoders vs decoders (the question from our earlier lesson)

| | **Encoder** (BERT family) | **Decoder** (GPT / Llama) |
|---|---|---|
| Attention | bidirectional: every token sees every token | causal: a token sees only *previous* tokens |
| Output | a vector per token → pooled into **one vector per text** | probability of the **next token** |
| Good at | understanding, similarity, classification | generating text |
| In this project | BGE embedder, MiniLM cross-encoder | Llama 3.2 |

The original Transformer (2017) had *both* halves (encoder-decoder, as in T5 and
translation models). We use the halves separately: encoders to *find*, a decoder to *write*.
We don't train these from scratch (that costs millions of GPU-hours); we use
**pre-trained** models and (chapter 06) **fine-tune** them.

## 3. Dense retrieval (semantic search)

### Bi-encoder
The **same** encoder turns the query and each chunk into a vector *independently*:

```
"which course teaches Django?"  ──► encoder ──► q = [0.12, -0.40, ..., 0.07]   (384 numbers)
"Course: Web Engineering ... CRUD with Django ..."  ──► encoder ──► d = [...]
similarity = cos(q, d) = (q · d) / (|q| |d|)
```

Because chunk vectors are computed **once at ingestion**, a search only needs
**one** encoder call (for the query) plus fast vector math. That's why it scales.

- We L2-normalise vectors (`normalize_embeddings=True`), so `|q| = |d| = 1` and the
  cosine is just a dot product.
- **Pooling:** BGE uses the `[CLS]` token's vector as the sentence vector; MiniLM
  used the mean of all token vectors.
- **Query instruction:** BGE was trained with the prefix
  `"Represent this sentence for searching relevant passages: "` on *queries only*.
  Queries and passages look different (short question vs long text), and this
  asymmetric setup helps. That's `settings.query_instruction`.

### Why we switched from all-MiniLM-L6-v2 to bge-small-en-v1.5
| | all-MiniLM-L6-v2 | bge-small-en-v1.5 |
|---|---|---|
| Max tokens | **256** | **512** |
| Dimensions | 384 | 384 |
| Retrieval quality (MTEB benchmark) | lower | clearly higher |

v1's 2,500-char chunks (≈600 tokens) were cut at 256 tokens, so most of each chunk was invisible.

### Vector database: ChromaDB + HNSW
Comparing the query with all 1,544 vectors is fine here, but for millions of vectors
we need an **Approximate Nearest Neighbour (ANN)** index. Chroma uses **HNSW**
(Hierarchical Navigable Small World graphs): vectors are nodes linked to similar
neighbours in several layers, like an express highway on top of local roads.
Search hops greedily toward the query: `O(log n)` instead of `O(n)`, with ~99%
recall. `metadata={"hnsw:space": "cosine"}` selects the distance metric.

**We compute embeddings ourselves** and pass `embeddings=` to Chroma (instead of
giving Chroma an embedding function). That gives us full control: batch size,
normalisation, the query prefix, and a fine-tuned local model path.

**Strength:** paraphrases. "web dev course" ≈ "Web Engineering".
**Weakness:** exact rare tokens. A course code like `M4220252` has no "meaning", so its vector is fuzzy.

## 4. Sparse retrieval: BM25

BM25 is the classic search-engine formula (Lucene, Elasticsearch). For a query
`q = {t1, t2, …}` and document `d`:

```
            Σ   IDF(t) ·        f(t,d) · (k1 + 1)
score(d) =  t∈q          ─────────────────────────────────────
                          f(t,d) + k1 · (1 − b + b · |d| / avgdl)

IDF(t) = ln( (N − n(t) + 0.5) / (n(t) + 0.5) + 1 )
```

- `f(t,d)`: how often term t appears in d (**TF**), with diminishing returns controlled by `k1≈1.5`
- `IDF`: rare terms count more ("m4220252" ≫ "course")
- `|d|/avgdl`: long documents are penalised a bit (`b≈0.75`)

It's called **sparse** because a document is represented as a vector over the
whole vocabulary that is mostly zeros.

### The tokenizer matters (v1 bug)
v1 used `text.lower().split(" ")`:
```
"engineering,"  "engineering\n"  "engineering"   → three different "words"!
```
v2's `tokenize()` uses the regex `[a-z0-9]+(?:[.+#][a-z0-9]+)*`, which keeps
`m4220252`, `html5`, `node.js` and `c++`-style tokens, and drops stopwords
("the", "what", "is"…) that only add noise.

**Strength:** exact matches (codes, names, jargon). **Weakness:** no synonyms.

## 5. Fusion: Reciprocal Rank Fusion (RRF)

Dense gives cosine similarities (0–1); BM25 gives unbounded scores (0–30+). You
can't simply add them. **RRF ignores scores and uses only ranks:**

```
RRF(d) = Σ over retrievers  1 / (k + rank_r(d))      k = 60
```

| chunk | dense rank | BM25 rank | RRF |
|---|---|---|---|
| A | 1 | 2 | 1/61 + 1/62 = 0.0325 |
| C | 3 | 1 | 1/63 + 1/61 = 0.0323 |
| B | 2 | — | 1/62 = 0.0161 |

Documents that *both* methods like rise to the top. `k=60` (from the original
2009 paper) keeps the #1 spot from dominating. See `reciprocal_rank_fusion()`
and its unit test in [tests/test_retrieval_logic.py](../tests/test_retrieval_logic.py).

## 6. Re-ranking: the cross-encoder

A **cross-encoder** reads query and chunk **together** in one Transformer pass:

```
[CLS] which course teaches Django? [SEP] Course: Web Engineering ... Django ... [SEP]  ──► 7.3
```

Every query token can attend to every chunk token, so it understands
"*does this passage answer this question?*" far better than comparing two
separately-made vectors. It outputs a relevance **logit** (unbounded; higher = better).

The catch is cost: you can't pre-compute anything, so each candidate needs a full
model pass. Hence the funnel:

```
1,544 chunks ─(cheap: dense 25 + BM25 25)─► ~40 ─(RRF)─► 12 ─(expensive cross-encoder)─► 6
```

This **retrieve-then-rerank** funnel is the standard industry pattern. Model:
`ms-marco-MiniLM-L-6-v2`, trained on Bing search logs (MS MARCO).

## 7. Filters

If the student names exactly one year ("…in the 2024 syllabus"), `detect_year()`
applies `where={"year_2024": True}` in Chroma and masks BM25 scores to `-inf` for
other years. The web UI also has a year dropdown.

## 8. Retrieval in numbers

See chapter 05 for the measured ablation (dense vs sparse vs hybrid vs
hybrid+rerank). The point of the ablation is to *prove* each stage helps,
instead of assuming it.

## Exercises
1. In a Python shell: `r = HybridRetriever(); r.dense_search("M4220252", 5)` vs
   `r.sparse_search("M4220252", 5)`. Which finds Web Engineering?
2. Set `DUK_RRF_K=1` and `DUK_RRF_K=500`, re-run the eval. What changes, and why?
3. Set `rerank=False` in `search()` and measure the latency difference.
