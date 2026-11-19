"""
Hybrid retriever: dense + sparse → Reciprocal Rank Fusion → cross-encoder.

    query ─┬─► bi-encoder  ─► Chroma (cosine)  ─► top fetch_k ─┐
           │                                                     ├─► RRF ─► top rerank_k ─► cross-encoder ─► top_k
           └─► tokenizer   ─► BM25 (keywords)  ─► top fetch_k ─┘

Why each stage exists
    Dense   finds paraphrases ("web dev course" ≈ "Web Engineering")
    Sparse  nails exact tokens (course codes like M4220252, "CRUD", "Django")
    RRF     merges the two ranked lists without needing comparable scores
    Rerank  a cross-encoder reads query+chunk *together* — slower, much sharper
"""

from __future__ import annotations

import pickle
import re
import sys
from dataclasses import dataclass, field

import chromadb
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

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

        self.embedder = SentenceTransformer(s.embedding_model)
        client = chromadb.PersistentClient(path=str(s.chroma_dir))
        self.collection = client.get_collection(s.collection_name)
        self.reranker = (
            CrossEncoder(s.cross_encoder_model, max_length=512) if load_reranker else None
        )

        self.years = sorted({y for m in self.metadatas for y in m["years"].split(",") if y})

        # section_id → chunk indices in reading order (for small-to-big expansion)
        self.section_parts: dict[str, list[int]] = {}
        for i, m in enumerate(self.metadatas):
            self.section_parts.setdefault(m.get("section_id", self.ids[i]), []).append(i)
        for parts in self.section_parts.values():
            parts.sort(key=lambda i: self.metadatas[i].get("part", 0))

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

    def dense_search(self, query: str, k: int, year: str | None = None) -> list[str]:
        q = self.embedder.encode(
            self.settings.query_instruction + query, normalize_embeddings=True
        )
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

    # ---------------- full pipeline ----------------

    def search(
        self,
        query: str,
        top_k: int | None = None,
        year: str | None = None,
        rerank: bool = True,
    ) -> list[RetrievedChunk]:
        s = self.settings
        top_k = top_k or s.top_k
        if year and year not in self.years:
            year = None

        dense = self.dense_search(query, s.fetch_k, year)
        sparse = self.sparse_search(query, s.fetch_k, year)
        fused = reciprocal_rank_fusion([dense, sparse], k=s.rrf_k)

        dense_rank = {cid: r for r, cid in enumerate(dense, 1)}
        sparse_rank = {cid: r for r, cid in enumerate(sparse, 1)}

        candidates = sorted(fused, key=fused.get, reverse=True)[: s.rerank_k]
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

        return diversify(results)[:top_k]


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


_YEAR = re.compile(r"\b(20[12]\d)\b")


def detect_year(query: str) -> str | None:
    """'compare the 2024 syllabus' → '2024'. Only used when exactly one year is named."""
    years = set(_YEAR.findall(query))
    return years.pop() if len(years) == 1 else None
