"""
Hybrid retriever: exact course-code boost + dense + sparse → RRF → cross-encoder → MMR.

    query ─┬─► exact code lookup (metadata boost) ─────────────────────────┐
           ├─► bi-encoder  ─► Chroma (cosine)  ─► top fetch_k ─────────────┼─► RRF ─► exclude seen ─► rerank ─► MMR
           └─► tokenizer   ─► BM25 (keywords)  ─► top fetch_k ─────────────┘

Production upgrades:
    - Two-tier LRU cache (exact normalized + semantic cosine >= 0.96)
    - O(1) pinned section hydration (get_sections_by_ids) for zero-latency follow-ups
    - Seen-section exclusion (exclude_section_ids) for delta / "other courses" queries
    - Maximal Marginal Relevance (MMR) diversification to remove near-duplicate passages
    - Lazy heavy ML imports so lightweight modules & unit tests load in milliseconds
"""

from __future__ import annotations

import pickle
import re
import sys
from dataclasses import dataclass, field

import numpy as np

from .cache import RetrievalCache
from .config import Settings, get_settings
from .pdf_processing import tokenize


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    rrf_score: float = 0.0
    rerank_score: float | None = None
    ranks: dict = field(default_factory=dict)   # {"dense": 3, "sparse": 1}

    @property
    def label(self) -> str:
        m = self.metadata
        course = m.get("course_title") or "Programme overview"
        code = f" ({m['course_code']})" if m.get("course_code") else ""
        return f"{course}{code} · {m.get('years', '?')}"


def reciprocal_rank_fusion(rank_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """
    RRF score(d) = Σ over lists of 1 / (k + rank_of_d_in_list)

    Ranks start at 1. A document ranked high in *either* list gets a good
    score, and one ranked high in *both* gets the best score. k (=60 in the
    original paper) dampens the influence of the very top positions.
    """
    scores: dict[str, float] = {}
    for ranked in rank_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


_COURSE_CODE = re.compile(r"\b([A-Z]{1,4}\d{3,7}[A-Z]?)\b")
_IGNORE_CODES = re.compile(r"^(?:CO|PO|PEO|PSO)\d+$", re.IGNORECASE)


def extract_course_codes(query: str) -> list[str]:
    """Extract DUK-style course codes like 'M4220252' or 'CS301' (ignoring CO1/PO1)."""
    found = []
    for raw in _COURSE_CODE.findall(query.upper()):
        if not _IGNORE_CODES.match(raw) and raw not in found:
            found.append(raw)
    return found


class HybridRetriever:
    def __init__(self, settings: Settings | None = None, load_reranker: bool = True):
        self.settings = s = settings or get_settings()

        if not s.bm25_path.exists():
            sys.exit(f"Index not found at {s.bm25_path}. Run: python -m duk_tutor.ingest")

        with open(s.bm25_path, "rb") as f:
            store = pickle.load(f)
        self.bm25 = store["bm25"]
        self.ids: list[str] = store["ids"]
        self.texts: list[str] = store["texts"]
        self.metadatas: list[dict] = store["metadatas"]
        self.index_of = {cid: i for i, cid in enumerate(self.ids)}

        if store.get("embedding_model") != s.embedding_model:
            # Vectors from model A are meaningless to model B — re-ingest!
            sys.exit(
                f"Index was built with '{store.get('embedding_model')}' but "
                f"DUK_EMBEDDING_MODEL is '{s.embedding_model}'. Re-run ingestion."
            )

        # Lazy heavy imports so unit tests / CLI helpers don't pay PyTorch startup cost
        import chromadb
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.embedder = SentenceTransformer(s.embedding_model)
        client = chromadb.PersistentClient(path=str(s.chroma_dir))
        self.collection = client.get_collection(s.collection_name)
        self.reranker = (
            CrossEncoder(s.cross_encoder_model, max_length=512) if load_reranker else None
        )

        self.years = sorted({y for m in self.metadatas for y in m["years"].split(",") if y})

        # section_id → chunk indices in reading order (for small-to-big expansion & O(1) pinning)
        self.section_parts: dict[str, list[int]] = {}
        self.code_to_ids: dict[str, list[str]] = {}
        for i, m in enumerate(self.metadatas):
            self.section_parts.setdefault(m.get("section_id", self.ids[i]), []).append(i)
            code = (m.get("course_code") or "").strip().upper()
            if code:
                self.code_to_ids.setdefault(code, []).append(self.ids[i])
        for parts in self.section_parts.values():
            parts.sort(key=lambda i: self.metadatas[i].get("part", 0))

        self.cache = RetrievalCache(
            max_entries=s.cache_max_entries,
            semantic_threshold=s.semantic_cache_threshold,
        )

    # ---------------- O(1) pinned section hydration ----------------

    def get_sections_by_ids(self, section_ids: list[str]) -> list[RetrievedChunk]:
        """
        Hydrate already-pinned course sections directly from memory (0 ms retrieval).
        Used when the Turn Router detects a follow-up on the active conversation course.
        """
        out: list[RetrievedChunk] = []
        seen: set[str] = set()
        for sid in section_ids:
            if not sid or sid in seen:
                continue
            parts = self.section_parts.get(sid)
            if not parts:
                # Fallback: sid might be a raw chunk_id
                idx = self.index_of.get(sid)
                if idx is None:
                    continue
                parts = [idx]
            first = parts[0]
            base = RetrievedChunk(
                chunk_id=self.ids[first],
                text=self.texts[first],
                metadata=dict(self.metadatas[first]),
                rrf_score=1.0,
                rerank_score=5.0,   # pinned from verified prior retrieval
                ranks={"pinned": 1},
            )
            out.append(self.full_section(base) if self.settings.expand_sections else base)
            seen.add(sid)
        return out

    # ---------------- small-to-big: re-assemble a whole section ----------------

    def full_section(self, chunk: RetrievedChunk) -> RetrievedChunk:
        """
        Return the WHOLE course section a chunk belongs to, parts stitched in order.

        Small chunks are good for *finding* (precise vectors, sharp reranking),
        but a question like "give me the Web Engineering syllabus" needs the
        whole course. Before this, the LLM got "part 1 of one copy + part 2 of
        another year" and concluded module 4 and the references did not exist.
        """
        idx = self.section_parts.get(chunk.metadata.get("section_id", ""), [])
        if len(idx) <= 1:
            return chunk
        header, _, body = self.texts[idx[0]].partition("\n\n")
        for i in idx[1:]:
            body = stitch(body, self.texts[i].partition("\n\n")[2])
        return RetrievedChunk(
            chunk_id=f"{chunk.metadata['section_id']}-full",
            text=f"{header}\n\n{body}",
            metadata={**chunk.metadata, "part": "all"},
            rrf_score=chunk.rrf_score,
            rerank_score=chunk.rerank_score,
            ranks=chunk.ranks,
        )

    def assemble_context(
        self, ranked: list[RetrievedChunk], budget_chars: int, max_sources: int
    ) -> list[RetrievedChunk]:
        """
        Turn ranked chunks into prompt sources within a size budget.

        Walk the ranking; for each new section, use the full section if it
        still fits the budget, otherwise just the chunk. Chunks of a section
        already included are skipped (their text is already in there).
        """
        sources, used, seen_sections = [], 0, set()
        for c in ranked:
            sid = c.metadata.get("section_id", c.chunk_id)
            if sid in seen_sections:
                continue
            full = self.full_section(c) if self.settings.expand_sections else c
            pick = full if used + len(full.text) <= budget_chars else c
            if used + len(pick.text) > budget_chars and sources:
                continue
            sources.append(pick)
            used += len(pick.text)
            seen_sections.add(sid)
            if len(sources) >= max_sources:
                break
        return sources

    # ---------------- individual retrievers ----------------

    def encode_query(self, query: str) -> np.ndarray:
        return self.embedder.encode(
            self.settings.query_instruction + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def dense_search(
        self, query: str, k: int, year: str | None = None, query_vec: np.ndarray | None = None
    ) -> list[str]:
        q = self.encode_query(query) if query_vec is None else query_vec
        res = self.collection.query(
            query_embeddings=[q.tolist()],
            n_results=k,
            where={f"year_{year}": True} if year else None,
            include=[],
        )
        return res["ids"][0]

    def sparse_search(self, query: str, k: int, year: str | None = None) -> list[str]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        if year:
            mask = np.array([f"year_{year}" in m for m in self.metadatas])
            scores = np.where(mask, scores, -np.inf)
        # argsort is ascending; take the last k reversed = top k
        top = np.argsort(scores)[::-1][:k]
        return [self.ids[i] for i in top if scores[i] > 0]

    def code_search(self, query: str, year: str | None = None) -> list[str]:
        """Exact metadata lookup when the student names a course code (e.g. M4220252)."""
        hits: list[str] = []
        for code in extract_course_codes(query):
            for cid in self.code_to_ids.get(code, []):
                if year and f"year_{year}" not in self.metadatas[self.index_of[cid]]:
                    continue
                if cid not in hits:
                    hits.append(cid)
        return hits

    # ---------------- full pipeline ----------------

    def search_with_meta(
        self,
        query: str,
        top_k: int | None = None,
        year: str | None = None,
        rerank: bool = True,
        exclude_section_ids: set[str] | None = None,
        use_cache: bool = True,
    ) -> tuple[list[RetrievedChunk], str]:
        """
        Run retrieval and return (chunks, retrieval_mode), where retrieval_mode is one of:
            cache_hit_exact | cache_hit_semantic | fresh
        """
        s = self.settings
        top_k = top_k or s.top_k
        if year and year not in self.years:
            year = None

        # Tier 1: Exact normalized cache (0 neural inference!)
        if use_cache and rerank:
            exact = self.cache.get_exact(query, year, exclude_section_ids)
            if exact is not None:
                return exact[:top_k], "cache_hit_exact"

        # Compute query vector ONCE — reused for both Tier 2 semantic cache and Chroma search
        q_vec = self.encode_query(query)

        # Tier 2: Semantic cosine cache (skips Chroma + BM25 + slow Cross-Encoder!)
        if use_cache and rerank:
            sem = self.cache.get_semantic(q_vec, year, exclude_section_ids)
            if sem is not None:
                return sem[:top_k], "cache_hit_semantic"

        if use_cache and rerank:
            self.cache.record_miss()

        dense = self.dense_search(query, s.fetch_k, year, query_vec=q_vec)
        sparse = self.sparse_search(query, s.fetch_k, year)
        code_hits = self.code_search(query, year)

        rank_lists = [dense, sparse]
        if code_hits:
            # Give exact course-code hits strong weight in RRF
            rank_lists.extend([code_hits, code_hits])
        fused = reciprocal_rank_fusion(rank_lists, k=s.rrf_k)

        dense_rank = {cid: r for r, cid in enumerate(dense, 1)}
        sparse_rank = {cid: r for r, cid in enumerate(sparse, 1)}

        ordered_ids = sorted(fused, key=fused.get, reverse=True)
        if exclude_section_ids:
            ordered_ids = [
                cid
                for cid in ordered_ids
                if self.metadatas[self.index_of[cid]].get("section_id", cid)
                not in exclude_section_ids
            ]

        candidates = ordered_ids[: s.rerank_k]
        results = [
            RetrievedChunk(
                chunk_id=cid,
                text=self.texts[self.index_of[cid]],
                metadata=self.metadatas[self.index_of[cid]],
                rrf_score=fused[cid],
                ranks={"dense": dense_rank.get(cid), "sparse": sparse_rank.get(cid)},
            )
            for cid in candidates
        ]

        if rerank and self.reranker and results:
            scores = self.reranker.predict([(query, r.text) for r in results])
            for r, score in zip(results, scores):
                r.rerank_score = float(score)
            results.sort(key=lambda r: r.rerank_score, reverse=True)

        deduped = diversify(results)
        final = mmr_diversify(deduped, top_k=max(top_k, s.top_k * 2), lambda_param=s.mmr_lambda)

        if use_cache and rerank:
            self.cache.put(
                query,
                final,
                year=year,
                exclude_section_ids=exclude_section_ids,
                embedding=q_vec,
            )

        return final[:top_k], "fresh"

    def search(
        self,
        query: str,
        top_k: int | None = None,
        year: str | None = None,
        rerank: bool = True,
        exclude_section_ids: set[str] | None = None,
        use_cache: bool = True,
    ) -> list[RetrievedChunk]:
        results, _ = self.search_with_meta(
            query,
            top_k=top_k,
            year=year,
            rerank=rerank,
            exclude_section_ids=exclude_section_ids,
            use_cache=use_cache,
        )
        return results


def stitch(a: str, b: str, max_overlap: int = 800) -> str:
    """
    Join two consecutive sliding-window chunks, removing the overlap.

    Chunk b starts with the last ~200 characters of chunk a. Find the longest
    prefix of b that is also a suffix of a, and append only the rest.
    """
    for k in range(min(len(a), len(b), max_overlap), 19, -1):
        if a.endswith(b[:k]):
            return a + b[k:]
    return f"{a} {b}"


def diversify(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """
    Keep only the best-ranked chunk per (course, part, years).

    Some programmes ship a near-identical variant of a shared course page
    (e.g. Web Engineering 2026 in the FinTech PDF). Both variants rank high,
    so without this the prompt holds the same text twice — wasted tokens,
    which on CPU means a slower first token. Different YEARS are kept,
    because syllabi genuinely change between years.
    """
    seen, unique = set(), []
    for r in results:
        m = r.metadata
        part = r.chunk_id.rsplit("-c", 1)[-1]
        course = m.get("course_title", "").lower() or m.get("section_id", r.chunk_id)
        key = (course, part, m.get("years", ""))
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def mmr_diversify(
    results: list[RetrievedChunk], top_k: int, lambda_param: float = 0.72
) -> list[RetrievedChunk]:
    """
    Maximal Marginal Relevance (MMR) selection over ranked chunks.

        MMR(d) = λ * norm_relevance(d) - (1 - λ) * max_{s ∈ selected} jaccard(d, s)

    Always keeps the #1 ranked chunk first, then greedily selects remaining
    chunks that balance relevance against novelty (so two near-identical
    course descriptions don't crowd out complementary context).
    """
    if len(results) <= 1 or top_k <= 1:
        return results[:top_k]

    has_rerank = any(r.rerank_score is not None for r in results)
    if has_rerank:
        # Sigmoid-normalize cross-encoder logits into (0, 1) without distorting
        # tiny gaps between two equally relevant chunks (unlike min-max scaling).
        rel = [
            float(1.0 / (1.0 + np.exp(-np.clip((r.rerank_score or 0.0) / 2.0, -20.0, 20.0))))
            for r in results
        ]
    else:
        raw_scores = [r.rrf_score for r in results]
        hi = max(raw_scores) or 1.0
        rel = [s / hi for s in raw_scores]
    token_sets = [set(tokenize(r.text)) for r in results]

    selected_idx = [0]
    remaining = list(range(1, len(results)))

    while remaining and len(selected_idx) < top_k:
        best_i = remaining[0]
        best_score = -1e9
        for i in remaining:
            max_sim = max(_jaccard(token_sets[i], token_sets[j]) for j in selected_idx)
            score = lambda_param * rel[i] - (1.0 - lambda_param) * max_sim
            if score > best_score:
                best_score = score
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [results[i] for i in selected_idx]


_YEAR = re.compile(r"\b(20[12]\d)\b")


def detect_year(query: str) -> str | None:
    """'compare the 2024 syllabus' → '2024'. Only used when exactly one year is named."""
    years = set(_YEAR.findall(query))
    return years.pop() if len(years) == 1 else None
