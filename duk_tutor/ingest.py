"""
Ingestion pipeline: PDFs → deduplicated documents → chunks → indexes.

Outputs
    data/vectordb/        ChromaDB collection (dense vectors, for semantic search)
    data/bm25_index.pkl   BM25 index + chunk store (sparse, for keyword search)
    data/chunks.jsonl     every chunk as JSON (used by evals and fine-tuning)

Usage
    python -m duk_tutor.ingest            # full rebuild
    python -m duk_tutor.ingest --resume   # continue an interrupted run
"""

from __future__ import annotations

import json
import pickle
import sys
import time

import chromadb
from rank_bm25 import BM25Okapi
from rich.console import Console
from rich.progress import track
from sentence_transformers import SentenceTransformer

from .config import Settings, get_settings
from .pdf_processing import (
    SourceDocument,
    chunk_documents,
    clean_text,
    content_hash,
    extract_text,
    parse_path_metadata,
    tokenize,
)

console = Console()


def load_documents(settings: Settings) -> list[SourceDocument]:
    """
    Read every PDF and merge identical ones.

    DUK publishes ONE combined syllabus per school, linked from every
    programme page. Without deduplication the same chunk would be indexed
    up to 5 times and would crowd every other result out of the top-k.
    """
    pdfs = sorted(settings.pdf_dir.rglob("*.pdf"))
    if not pdfs:
        console.print(f"[red]No PDFs in {settings.pdf_dir}. Run the crawler first.[/red]")
        sys.exit(1)

    docs: dict[str, SourceDocument] = {}
    unreadable = []

    for path in track(pdfs, description="Extracting PDFs...", console=console):
        text = clean_text(extract_text(path))
        if len(text) < 200:
            unreadable.append(path)
            continue

        meta = parse_path_metadata(path)
        key = content_hash(text)
        doc = docs.setdefault(key, SourceDocument(text=text, school=meta["school"]))
        if meta["program"] not in doc.programs:
            doc.programs.append(meta["program"])
        if meta["year"] not in doc.years:
            doc.years.append(meta["year"])
        doc.paths.append(str(path))

    for doc in docs.values():
        doc.programs.sort()
        doc.years.sort()

    console.print(
        f"[green]✓[/green] {len(pdfs)} PDFs → [bold]{len(docs)}[/bold] unique documents"
    )
    for path in unreadable:
        console.print(f"  [yellow]⚠ unreadable / empty, skipped:[/yellow] {path}")

    return list(docs.values())


def ingest(settings: Settings | None = None, resume: bool = False) -> None:
    settings = settings or get_settings()
    started = time.perf_counter()

    console.rule("[bold cyan]DUK Tutor — Ingestion")

    # ---- 1. Documents & chunks ----
    documents = load_documents(settings)
    chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
    n_sections = len({c.metadata["section_id"] for c in chunks})
    n_courses = len({c.metadata["section_id"] for c in chunks if c.metadata["course_title"]})
    console.print(
        f"[green]✓[/green] {n_sections} unique sections ({n_courses} course pages) → "
        f"[bold]{len(chunks)}[/bold] chunks"
    )

    # ---- 2. Dense index (embeddings → Chroma) ----
    console.print(f"[yellow]⧗[/yellow] Loading embedding model [dim]{settings.embedding_model}[/dim]")
    embedder = SentenceTransformer(settings.embedding_model)

    texts = [c.text for c in chunks]

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    if not resume:
        try:
            client.delete_collection(settings.collection_name)
        except Exception:
            pass  # first run: nothing to delete

    collection = client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine", "embedding_model": settings.embedding_model},
    )
    if collection.metadata.get("embedding_model") != settings.embedding_model:
        console.print("[red]Existing collection uses another embedding model; run without --resume.[/red]")
        sys.exit(1)

    # Resumable: embed + store in small slices. If the process dies (e.g. out
    # of memory) `--resume` continues where it stopped instead of restarting.
    existing = set(collection.get(include=[])["ids"])
    todo = [c for c in chunks if c.chunk_id not in existing]
    if existing:
        console.print(f"[green]✓[/green] {len(existing)} chunks already embedded, {len(todo)} to go")

    slice_size = 64
    for i in track(range(0, len(todo), slice_size), description="Embedding → Chroma...", console=console):
        part = todo[i : i + slice_size]
        # Documents are embedded WITHOUT the query instruction; only queries get it.
        vectors = embedder.encode(
            [c.text for c in part],
            batch_size=settings.embed_batch_size,
            normalize_embeddings=True,   # unit vectors → dot product == cosine similarity
            convert_to_numpy=True,
        )
        collection.add(
            ids=[c.chunk_id for c in part],
            documents=[c.text for c in part],
            metadatas=[c.metadata for c in part],
            embeddings=vectors.tolist(),
        )

    # ---- 3. Sparse index (BM25) + chunk store ----
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    with open(settings.bm25_path, "wb") as f:
        pickle.dump(
            {
                "bm25": bm25,
                "ids": [c.chunk_id for c in chunks],
                "texts": texts,
                "metadatas": [c.metadata for c in chunks],
                "embedding_model": settings.embedding_model,
            },
            f,
        )

    # ---- 4. Plain-text export for evals / fine-tuning ----
    chunks_path = settings.data_dir / "chunks.jsonl"
    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"id": c.chunk_id, "text": c.text, "metadata": c.metadata}, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - started
    console.rule("[bold green]Ingestion complete")
    console.print(f"  Unique documents : {len(documents)}")
    console.print(f"  Chunks           : {len(chunks)}")
    console.print(f"  Embedding model  : {settings.embedding_model}")
    console.print(f"  Vector DB        : {settings.chroma_dir} ({settings.collection_name})")
    console.print(f"  BM25 index       : {settings.bm25_path}")
    console.print(f"  Chunk export     : {chunks_path}")
    console.print(f"  Time             : {elapsed:.1f}s")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build the DUK Tutor indexes")
    ap.add_argument("--resume", action="store_true", help="keep already-embedded chunks")
    ingest(resume=ap.parse_args().resume)
