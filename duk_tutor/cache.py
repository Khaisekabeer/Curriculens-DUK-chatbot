"""
Two-tier LRU retrieval cache (Exact Normalized + Semantic Cosine Similarity).

Why two tiers:
    Tier 1 (Exact):    "Web Engineering syllabus?" == "web engineering syllabus"
                       → O(1) dictionary lookup (< 0.1 ms, zero neural inference).
    Tier 2 (Semantic): "modules of web engineering" ≈ "web engineering modules"
                       → cosine similarity >= 0.96 against cached unit query vectors
                       → skips ChromaDB, BM25, and the slow 12-pair Cross-Encoder!
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

_SPACE = re.compile(r"\s+")
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")


def normalize_query(query: str) -> str:
    q = _SPACE.sub(" ", query.strip().lower())
    return _EDGE_PUNCT.sub("", q)


@dataclass
class _CacheEntry:
    results: list[Any]
    year: str | None
    exclude_key: tuple[str, ...]
    embedding: np.ndarray | None = None


class RetrievalCache:
    """Thread-safe LRU cache supporting both exact and semantic hits."""

    def __init__(self, max_entries: int = 256, semantic_threshold: float = 0.96):
        self.max_entries = max(1, max_entries)
        self.semantic_threshold = semantic_threshold
        self._store: OrderedDict[tuple[str, str | None, tuple[str, ...]], _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    @staticmethod
    def _key(
        query: str, year: str | None, exclude_section_ids: set[str] | None
    ) -> tuple[str, str | None, tuple[str, ...]]:
        exc = tuple(sorted(exclude_section_ids)) if exclude_section_ids else ()
        return (normalize_query(query), year, exc)

    def get_exact(
        self,
        query: str,
        year: str | None = None,
        exclude_section_ids: set[str] | None = None,
    ) -> list[Any] | None:
        key = self._key(query, year, exclude_section_ids)
        with self._lock:
            entry = self._store.get(key)
            if entry is not None:
                self._store.move_to_end(key)
                self.exact_hits += 1
                return list(entry.results)
        return None

    def get_semantic(
        self,
        query_embedding: np.ndarray,
        year: str | None = None,
        exclude_section_ids: set[str] | None = None,
    ) -> list[Any] | None:
        exc = tuple(sorted(exclude_section_ids)) if exclude_section_ids else ()
        best_sim = -1.0
        best_key = None
        best_results = None

        with self._lock:
            for key, entry in self._store.items():
                if entry.year != year or entry.exclude_key != exc or entry.embedding is None:
                    continue
                sim = float(np.dot(query_embedding, entry.embedding))
                if sim > best_sim:
                    best_sim = sim
                    best_key = key
                    best_results = entry.results
            if best_key is not None and best_sim >= self.semantic_threshold:
                self._store.move_to_end(best_key)
                self.semantic_hits += 1
                return list(best_results)
        return None

    def put(
        self,
        query: str,
        results: list[Any],
        *,
        year: str | None = None,
        exclude_section_ids: set[str] | None = None,
        embedding: np.ndarray | None = None,
    ) -> None:
        key = self._key(query, year, exclude_section_ids)
        exc = key[2]
        with self._lock:
            self._store[key] = _CacheEntry(
                results=list(results),
                year=year,
                exclude_key=exc,
                embedding=embedding,
            )
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def record_miss(self) -> None:
        with self._lock:
            self.misses += 1

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self.exact_hits + self.semantic_hits + self.misses
            hit_rate = round((self.exact_hits + self.semantic_hits) / total, 3) if total else 0.0
            return {
                "size": len(self._store),
                "exact_hits": self.exact_hits,
                "semantic_hits": self.semantic_hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
            }
