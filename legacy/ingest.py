"""
DUK RAG Chatbot — Ingestion Pipeline
=====================================

Reads all crawled PDF syllabi, extracts text,
splits into chunks, generates embeddings, and
stores them in a local ChromaDB vector database.

Usage:
    python ingest.py
"""

import os
import re
import sys
import time
from pathlib import Path
import pickle
from rank_bm25 import BM25Okapi

import pymupdf
import chromadb
from chromadb.utils import embedding_functions
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)

console = Console()

# Silence annoying PyMuPDF warnings for slightly corrupted PDFs
pymupdf.TOOLS.mupdf_display_errors(False)


# ============================================================
# CONFIGURATION
# ============================================================

PDF_DIR = Path("data/pdfs")
CHROMA_DIR = Path("data/vectordb")
COLLECTION_NAME = "duk_syllabus"

# Chunking parameters
CHUNK_SIZE = 2500       # characters per chunk
CHUNK_OVERLAP = 400    # overlap between chunks

# Embedding model (runs locally via sentence-transformers)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract all text from a PDF using PyMuPDF."""

    try:
        doc = pymupdf.open(str(pdf_path))
        pages = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                pages.append(text)

        doc.close()
        return "\n\n".join(pages)

    except Exception as e:
        console.print(
            f"  [red]✗ Error reading {pdf_path.name}: {e}[/red]"
        )
        return ""


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text: str) -> str:
    """Clean extracted PDF text."""

    # Collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove form-feed characters
    text = text.replace("\x0c", "")

    # Normalize unicode dashes / quotes
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2018", "'")
    text = text.replace("\u2019", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')

    return text.strip()


# ============================================================
# CHUNKING
# ============================================================

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks."""

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # Try to break at a paragraph or sentence boundary
        if end < len(text):
            # Look for paragraph break
            para_break = text.rfind("\n\n", start, end)
            if para_break > start + chunk_size // 2:
                end = para_break + 2
            else:
                # Look for sentence break
                sent_break = text.rfind(". ", start, end)
                if sent_break > start + chunk_size // 2:
                    end = sent_break + 2

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


# ============================================================
# PARSE METADATA FROM PATH
# ============================================================

def parse_pdf_metadata(pdf_path: Path) -> dict:
    """
    Extract school, program, year from the PDF file path.

    Expected structure:
        data/pdfs/<school>/<program>/<year>.pdf
    """

    parts = pdf_path.parts

    # Find the index of "pdfs" in the path
    try:
        pdfs_idx = list(parts).index("pdfs")
    except ValueError:
        return {
            "school": "Unknown",
            "program": "Unknown",
            "year": "Unknown",
        }

    school = (
        parts[pdfs_idx + 1]
        .replace("_", " ")
        if pdfs_idx + 1 < len(parts)
        else "Unknown"
    )

    program = (
        parts[pdfs_idx + 2]
        .replace("_", " ")
        .replace(" - Digital University Kerala", "")
        .replace(" – Digital University Kerala", "")
        .strip()
        if pdfs_idx + 2 < len(parts)
        else "Unknown"
    )

    year = pdf_path.stem  # e.g., "2024"

    return {
        "school": school,
        "program": program,
        "year": year,
    }


# ============================================================
# DISCOVER ALL PDFs
# ============================================================

def discover_pdfs() -> list[Path]:
    """Find all PDF files in the data directory."""

    if not PDF_DIR.exists():
        console.print(
            "[red]✗ PDF directory not found. "
            "Run main.py first to crawl PDFs.[/red]"
        )
        sys.exit(1)

    pdfs = sorted(PDF_DIR.rglob("*.pdf"))

    if not pdfs:
        console.print(
            "[red]✗ No PDF files found in data/pdfs/. "
            "Run main.py first to crawl PDFs.[/red]"
        )
        sys.exit(1)

    return pdfs


# ============================================================
# MAIN INGESTION
# ============================================================

def ingest():
    """Run the full ingestion pipeline."""

    console.print()
    console.print(
        "[bold cyan]╔══════════════════════════════════════╗[/bold cyan]"
    )
    console.print(
        "[bold cyan]║   DUK RAG — Ingestion Pipeline      ║[/bold cyan]"
    )
    console.print(
        "[bold cyan]╚══════════════════════════════════════╝[/bold cyan]"
    )
    console.print()

    # ---- Discover PDFs ----
    pdfs = discover_pdfs()
    console.print(
        f"[green]✓[/green] Found [bold]{len(pdfs)}[/bold] PDF files\n"
    )

    # ---- Initialize ChromaDB ----
    console.print("[yellow]⧗[/yellow] Initializing vector database...")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Use sentence-transformers embedding function
    embedding_fn = (
        embedding_functions
        .SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    )

    # Delete existing collection if re-ingesting
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={
            "hnsw:space": "cosine"
        },
    )

    console.print(
        f"[green]✓[/green] ChromaDB ready at "
        f"[dim]{CHROMA_DIR}[/dim]\n"
    )

    # ---- Process each PDF ----
    all_chunks = []
    all_metadatas = []
    all_ids = []

    total_chars = 0
    skipped = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:

        task = progress.add_task(
            "Processing PDFs...",
            total=len(pdfs),
        )

        for pdf_path in pdfs:

            metadata = parse_pdf_metadata(pdf_path)

            progress.update(
                task,
                description=(
                    f"[cyan]{metadata['program'][:50]}... "
                    f"({metadata['year']})[/cyan]"
                ),
            )

            # Extract text
            raw_text = extract_text_from_pdf(pdf_path)

            if not raw_text:
                skipped += 1
                progress.advance(task)
                continue

            # Clean text
            cleaned = clean_text(raw_text)
            total_chars += len(cleaned)

            # Chunk text
            chunks = chunk_text(cleaned)

            for i, chunk in enumerate(chunks):

                chunk_id = (
                    f"{metadata['school']}_"
                    f"{metadata['program']}_"
                    f"{metadata['year']}_"
                    f"chunk{i:04d}"
                )

                # Sanitize ID (ChromaDB requires valid IDs)
                chunk_id = re.sub(r"[^a-zA-Z0-9_-]", "_", chunk_id)

                all_chunks.append(chunk)

                all_metadatas.append({
                    "school": metadata["school"],
                    "program": metadata["program"],
                    "year": metadata["year"],
                    "source_pdf": str(pdf_path),
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                })

                all_ids.append(chunk_id)

            progress.advance(task)

    console.print()

    # ---- Insert into ChromaDB ----
    if not all_chunks:
        console.print(
            "[red]✗ No text extracted from any PDF.[/red]"
        )
        return

    console.print(
        f"[yellow]⧗[/yellow] Embedding "
        f"[bold]{len(all_chunks)}[/bold] chunks..."
    )

    # ChromaDB handles batching internally, but
    # we batch to avoid memory issues with large sets.
    BATCH_SIZE = 200

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
     
        task = progress.add_task(
            "Embedding & storing...",
            total=len(all_chunks),
        )

        for i in range(0, len(all_chunks), BATCH_SIZE):

            batch_end = min(
                i + BATCH_SIZE,
                len(all_chunks)
            )

            collection.add(
                documents=all_chunks[i:batch_end],
                metadatas=all_metadatas[i:batch_end],
                ids=all_ids[i:batch_end],
            )

            progress.advance(
                task,
                advance=batch_end - i,
            )
    console.print("\n[yellow][/yellow] Building BM25 keyword index..")

    tokenized_corpus =[chunk.lower().split(" ")for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    bm25_data ={ 
        "bm25" : bm25,
        "chunks":all_chunks,
        "metadata":all_metadatas
    }
    with open("data/bm25_index.pkl","wb")as f:
        pickle.dump(bm25_data,f)

    console.print(f"[green]✓[/green] BM25 keyword index saved to [dim]data/bm25_index.pkl[/dim]")
    
    # ---- Summary ----
    console.print()
    console.print(
        "[bold green]"
        "╔══════════════════════════════════════╗"
        "[/bold green]"
    )
    console.print(
        "[bold green]"
        "║        Ingestion Complete ✓          ║"
        "[/bold green]"
    )
    console.print(
        "[bold green]"
        "╚══════════════════════════════════════╝"
        "[/bold green]"
    )
    console.print()
    console.print(f"  PDFs processed   : [bold]{len(pdfs) - skipped}[/bold]")
    console.print(f"  PDFs skipped     : [bold]{skipped}[/bold]")
    console.print(f"  Total chunks     : [bold]{len(all_chunks)}[/bold]")
    console.print(f"  Total characters : [bold]{total_chars:,}[/bold]")
    console.print(f"  Vector DB        : [dim]{CHROMA_DIR}[/dim]")
    console.print(f"  Embedding model  : [dim]{EMBEDDING_MODEL}[/dim]")
    console.print()
    console.print(
        "[cyan]Run [bold]python chatbot.py[/bold] "
        "to start chatting![/cyan]"
    )
    console.print()


if __name__ == "__main__":
    ingest()
