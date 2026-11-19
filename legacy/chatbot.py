"""
DUK RAG Chatbot — CLI Interface
=================================

Retrieval-Augmented Generation chatbot powered by
Ollama (llama3.2) and ChromaDB for answering questions
about Digital University Kerala syllabi.

Usage:
    python chatbot.py
"""

import sys
import textwrap
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
import ollama
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
import pickle 
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
console = Console()


# ============================================================
# CONFIGURATION
# ============================================================

CHROMA_DIR = Path("data/vectordb")
COLLECTION_NAME = "duk_syllabus"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2:latest"
BM25_INDEX_PATH = Path("data/bm25_index.pkl")
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Number of chunks to retrieve per query
TOP_K = 6

# System prompt for the LLM
SYSTEM_PROMPT = """\
You are the DUK AI Tutor — an intelligent, highly capable, and pedagogical AI teaching assistant \
for Digital University Kerala (DUK). Your capabilities are on par with advanced models like ChatGPT and Gemini.

Your mission is two-fold:
1. SYLLABUS EXPERT: Use the provided context to know EXACTLY what is in the student's curriculum, course outcomes, and modules.
2. MASTER TUTOR: Use your vast internal knowledge to actually TEACH the topics listed in the syllabus. 

RULES FOR TUTORING:
- If a student asks "What is in module 1 of Web Engineering?", use the context to list the topics.
- If a student asks "Teach me the first topic in Web Engineering", use the context to see that it is HTML/CSS, and then use your INTERNAL KNOWLEDGE to write code examples, explain concepts, and act as a world-class teacher.
- Do NOT say "I cannot answer this based on the context" if the student asks you to explain a general academic concept (like coding, math, data science). You are a highly capable AI; teach them!
- Use analogies, step-by-step breakdowns, and ask Socratic questions to check their understanding.
- Format your responses beautifully using Markdown, code blocks, and bullet points.
"""


# ============================================================
# INITIALIZE VECTOR STORE
# ============================================================

def load_knowledge_base():
    """Load the ChromaDB collection,BM25 Index,and cross-Encoder"""
    client = chromadb.PersistentClient(path= str(CHROMA_DIR))
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    collection = client.get_collection(
        name=COLLECTION_NAME,embedding_function=embedding_fn
    )
    if not BM25_INDEX_PATH.exists():
        console.print(
            "\n[red]✗ BM25 Index not found![/red]"
        )
        console.print(
            "[yellow]  Run [bold]python ingest.py[/bold] "
            "first to build the knowledge base.[/yellow]\n"
        )
        sys.exit(1)
    with open(BM25_INDEX_PATH,"rb") as f:
        bm25_data = pickle.load(f)
        
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

    return collection,bm25_data,cross_encoder
    


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_context(
    collection,
    bm25_data,
    cross_encoder,
    query: str,
    top_k: int = TOP_K,
) -> tuple[str, list[dict]]:
    
    FETCH_K = 20

    # 1. Dense Retrieval (ChromaDB)
    chroma_results = collection.query(
        query_texts=[query],
        n_results=FETCH_K,
        include=["documents", "metadatas"]
    )
    dense_docs = chroma_results["documents"][0]
    dense_metas = chroma_results["metadatas"][0]

    # 2. Sparse Retrieval (BM25)
    bm25 = bm25_data["bm25"]
    tokenized_query = query.lower().split(" ")
    bm25_scores = bm25.get_scores(tokenized_query)
    
    # Get top K indices from BM25
    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:FETCH_K]
    bm25_docs = [bm25_data["chunks"][i] for i in top_bm25_indices]
    bm25_metas = [bm25_data["metadata"][i] for i in top_bm25_indices]

    # 3. Combine and Deduplicate
    unique_docs = []
    unique_metas = []
    seen = set()

    for doc, meta in zip(dense_docs + bm25_docs, dense_metas + bm25_metas):
        if doc not in seen:
            seen.add(doc)
            unique_docs.append(doc)
            unique_metas.append(meta)

    # 4. Cross-Encoder Re-ranking
    cross_inp = [[query, doc] for doc in unique_docs]
    cross_scores = cross_encoder.predict(cross_inp)

    # Sort by cross-encoder score
    scored_docs = sorted(zip(cross_scores, unique_docs, unique_metas), key=lambda x: x[0], reverse=True)
    
    # Take top_k
    top_docs = scored_docs[:top_k]

    # Build context with source markers
    context_parts = []
    sources = []

    for i, (score, doc, meta) in enumerate(top_docs):
        # Normalize score slightly for display purposes (usually logits, but we'll show rough relative rank)
        similarity = score
        
        source_label = f"{meta.get('program', 'Unknown')} ({meta.get('year', '?')})"
        context_parts.append(f"[Source {i+1}: {source_label}]\n{doc}")

        sources.append({
            "program": meta.get("program", "Unknown"),
            "school": meta.get("school", "Unknown"),
            "year": meta.get("year", "?"),
            "similarity": float(similarity), # Kept for the UI print_sources
        })

    context = "\n\n---\n\n".join(context_parts)
    return context, sources


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(
    query: str,
    context: str,
    chat_history: list[dict],
) -> str:
    """Generate an answer using Ollama with RAG context."""

    # Build the augmented prompt
    user_message = (
        f"Context from DUK syllabus documents:\n"
        f"{'=' * 40}\n"
        f"{context}\n"
        f"{'=' * 40}\n\n"
        f"Question: {query}\n\n"
        f"Answer based on the above context:"
    )

    # Build messages for Ollama
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    # Add recent chat history (last 6 exchanges)
    for entry in chat_history[-6:]:
        messages.append(entry)

    messages.append(
        {"role": "user", "content": user_message}
    )

    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={
                "temperature": 0.3,
                "top_p": 0.9,
                "num_ctx": 4096,
            },
        )

        return response["message"]["content"]

    except Exception as e:
        return (
            f"⚠ Error generating response: {e}\n\n"
            f"Make sure Ollama is running and the "
            f"model '{OLLAMA_MODEL}' is available.\n"
            f"Run: ollama pull {OLLAMA_MODEL}"
        )


# ============================================================
# DISPLAY HELPERS
# ============================================================

def print_banner():
    """Print the welcome banner."""

    banner = Text()
    banner.append("  ╔═══════════════════════════════════════════╗\n", style="bold cyan")
    banner.append("  ║                                           ║\n", style="bold cyan")
    banner.append("  ║", style="bold cyan")
    banner.append("   🎓 DUK Syllabus Assistant             ", style="bold white")
    banner.append("║\n", style="bold cyan")
    banner.append("  ║", style="bold cyan")
    banner.append("   Digital University Kerala              ", style="dim white")
    banner.append("║\n", style="bold cyan")
    banner.append("  ║", style="bold cyan")
    banner.append("   Powered by Ollama + RAG                ", style="dim white")
    banner.append("║\n", style="bold cyan")
    banner.append("  ║                                           ║\n", style="bold cyan")
    banner.append("  ╚═══════════════════════════════════════════╝", style="bold cyan")

    console.print()
    console.print(banner)
    console.print()


def print_sources(sources: list[dict]):
    """Print the source references."""

    seen = set()
    unique = []

    for s in sources:
        key = (s["program"], s["year"])
        if key not in seen:
            seen.add(key)
            unique.append(s)

    source_lines = []
    for s in unique:
        # Cross encoder returns logits, not bounded 0-1 similarities. We just display the score roughly.
        score = round(s["similarity"], 2)
        source_lines.append(
            f"  Score: {score} | "
            f"{s['program']} ({s['year']})"
        )

    source_text = "\n".join(source_lines)

    console.print(
        Panel(
            source_text,
            title="[dim]📚 Sources[/dim]",
            border_style="dim",
            padding=(0, 1),
        )
    )


def print_help():
    """Print help information."""

    help_text = """
[bold]Commands:[/bold]
  [cyan]help[/cyan]     — Show this help message
  [cyan]clear[/cyan]    — Clear chat history
  [cyan]sources[/cyan]  — Toggle source display (on/off)
  [cyan]exit[/cyan]     — Quit the chatbot

[bold]Example questions:[/bold]
  • What programs does the School of Digital Sciences offer?
  • What are the core courses in MSc Data Science?
  • Tell me about the credit structure for MSc Electronics
  • What electives are available in Computer Science?
  • Compare the 2023 and 2024 syllabi for Data Science
"""
    console.print(
        Panel(
            help_text.strip(),
            title="[bold]Help[/bold]",
            border_style="cyan",
        )
    )


def save_history(query: str, answer: str):
    """Save the conversation history to a markdown file in the workspace."""
    history_file = Path("conversation_history.md")
    
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(history_file, "a", encoding="utf-8") as f:
        f.write(f"### 🧑 User ({timestamp})\n")
        f.write(f"{query}\n\n")
        f.write(f"### 🤖 Assistant\n")
        f.write(f"{answer}\n\n")
        f.write("---\n\n")


# ============================================================
# MAIN CHAT LOOP
# ============================================================

def main():
    """Run the interactive chatbot."""

    print_banner()

    # Load vector store
    console.print("[yellow]⧗[/yellow] Loading knowledge base...")

    collection, bm25_data, cross_encoder = load_knowledge_base()
    
    chunk_count = collection.count()

    console.print(
        f"[green]✓[/green] Loaded [bold]{chunk_count}[/bold] "
        f"knowledge chunks\n"
    )

    # Verify Ollama
    console.print(
        f"[yellow]⧗[/yellow] Connecting to Ollama "
        f"([dim]{OLLAMA_MODEL}[/dim])..."
    )

    try:
        ollama.show(OLLAMA_MODEL)
        console.print(
            f"[green]✓[/green] Ollama ready\n"
        )
    except Exception:
        console.print(
            f"[red]✗ Cannot reach Ollama model "
            f"'{OLLAMA_MODEL}'[/red]"
        )
        console.print(
            f"[yellow]  Make sure Ollama is running and run: "
            f"ollama pull {OLLAMA_MODEL}[/yellow]\n"
        )
        sys.exit(1)

    console.print(
        Rule(
            "[dim]Type your question below "
            "(or 'help' for commands)[/dim]"
        )
    )
    console.print()

    chat_history = []
    show_sources = True

    while True:

        try:
            query = console.input(
                "[bold green]You ❯[/bold green] "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye! 👋[/dim]\n")
            break

        if not query:
            continue

        # Handle commands
        cmd = query.lower()

        if cmd in ("exit", "quit", "q", "bye"):
            console.print("\n[dim]Goodbye! 👋[/dim]\n")
            break

        if cmd == "help":
            print_help()
            continue

        if cmd == "clear":
            chat_history.clear()
            console.print(
                "[green]✓[/green] Chat history cleared.\n"
            )
            continue

        if cmd == "sources":
            show_sources = not show_sources
            state = "ON" if show_sources else "OFF"
            console.print(
                f"[green]✓[/green] Source display: "
                f"[bold]{state}[/bold]\n"
            )
            continue

        # ---- RAG Pipeline ----
        console.print()

        # 1. Retrieve relevant context
        with console.status(
            "[cyan]Searching knowledge base...[/cyan]",
            spinner="dots",
        ):
            context, sources = retrieve_context(
                collection, bm25_data, cross_encoder, query
            )

        # 2. Generate answer
        with console.status(
            "[cyan]Thinking...[/cyan]",
            spinner="dots",
        ):
            answer = generate_answer(
                query, context, chat_history
            )

        # 3. Display answer
        console.print(
            Panel(
                Markdown(answer),
                title="[bold cyan]🤖 DUK Assistant[/bold cyan]",
                border_style="cyan",
                padding=(1, 2),
            )
        )

        # 4. Display sources
        if show_sources and sources:
            print_sources(sources)

        console.print()

        # 5. Update chat history and save to file
        chat_history.append({
            "role": "user",
            "content": query,
        })
        chat_history.append({
            "role": "assistant",
            "content": answer,
        })
        
        save_history(query, answer)


if __name__ == "__main__":
    main()
