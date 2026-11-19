"""
Central configuration.

Every setting can be overridden with an environment variable prefixed with
DUK_ (or from a .env file). Example:

    DUK_LLM_MODEL=duk-tutor  DUK_TOP_K=8  python -m duk_tutor.cli

This is what lets the exact same code run on your laptop and inside Docker:
only the environment changes, never the code.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DUK_",
        env_file=".env",
        extra="ignore",
    )

    # ---- Paths ----
    data_dir: Path = Path("data")
    pdf_dir: Path = Path("data/pdfs")
    chroma_dir: Path = Path("data/vectordb")
    bm25_path: Path = Path("data/bm25_index.pkl")
    chat_log_dir: Path = Path("data/chat_logs")
    collection_name: str = "duk_syllabus_v2"

    # ---- Chunking ----
    chunk_size: int = 1400          # characters (~350 tokens, fits a 512-token embedder)
    chunk_overlap: int = 200

    # ---- Models ----
    # Point this at "models/duk-embedder" after running finetune/train_embedder.py
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # BGE models expect this prefix on *queries* (not on documents)
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embed_batch_size: int = 8        # small = low RAM; raise to 32-64 on a big machine

    # ---- LLM (Ollama) ----
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "llama3.2:latest"
    temperature: float = 0.3
    # Context window. KV-cache memory grows linearly with it: 8192 made the
    # 3B model fail to load on a 4 GB GTX 1650. Prompt budget at 4096:
    # rules ~350 + 6 sources ~2,500 + trimmed history ~600 + answer.
    num_ctx: int = 4096
    history_chars: int = 600         # each history message is trimmed to this
    rewrite_followups: bool = True   # condense follow-up questions using history
    max_history_turns: int = 4       # user+assistant messages kept as memory

    # ---- Retrieval ----
    fetch_k: int = 25        # candidates from EACH retriever (dense, sparse)
    # Fused candidates sent to the cross-encoder. Measured on the golden set:
    # 30 → MRR 1.00 at 3.0 s p50; 12 → MRR 1.00 at 1.1 s p50. Cost is linear in k.
    rerank_k: int = 12
    top_k: int = 6           # max sources that go into the prompt
    # Prompt budget for sources. 4096-token window ≈ rules 450 + history 600
    # + sources ~1,800 (7,000 chars) + room for a long answer.
    context_budget_chars: int = 7000
    expand_sections: bool = True     # small-to-big: send whole course sections
    rrf_k: int = 60          # Reciprocal Rank Fusion constant
    # Below this top-1 cross-encoder score, sources are flagged low-confidence
    # (measured: in-scope ≥ -2.85, off-topic ≤ -8). See tutor.is_confident.
    min_rerank_score: float = -6.0

    # ---- API ----
    # Browser origins allowed to call the API from OTHER sites. The bundled UI is
    # served from the same origin, so a public server can use [] (env: DUK_CORS_ORIGINS='[]').
    cors_origins: list[str] = ["*"]
    # Max chat requests per client IP per minute. 0 = no limit (fine on your laptop;
    # set it on a public server so one visitor or bot can't hog a slow CPU LLM).
    rate_limit_per_minute: int = 0


@lru_cache
def get_settings() -> Settings:
    """Create settings once and reuse them (lru_cache makes this a singleton)."""
    return Settings()
