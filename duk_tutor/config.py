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
    db_path: Path = Path("data/curriculens.db")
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

    # ---- LLM (Gemini API + Ollama fallback + Teacher-Student Flywheel) ----
    # "auto" uses Gemini when DUK_GEMINI_API_KEY is set, otherwise Ollama.
    # Set DUK_CASCADE_MODE=true to route simple turns (smalltalk / quick credit lookups)
    # to the local quantized Student LLM while deep/complex turns go to the Gemini Teacher.
    llm_provider: str = "auto"
    cascade_mode: bool = False
    verify_min_score: float = 0.78
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite-preview"
    gemini_fallback_model: str = "gemini-3-flash-preview"
    gemini_max_tokens: int = 2048
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "llama3.2:latest"
    temperature: float = 0.35
    # Context window. KV-cache memory grows linearly with it: 8192 made the
    # 3B model fail to load on a 4 GB GTX 1650. Prompt budget at 4096:
    # rules ~350 + 6 sources ~2,500 + trimmed history ~600 + answer.
    num_ctx: int = 4096
    # Answer-length cap. On a 2-vCPU CPU server the model WRITES only ~6-9
    # tokens/s, so answer length dominates latency (400 words ≈ 70 s).
    # The prompt asks for concise answers; this is the hard stop.
    max_answer_tokens: int = 500
    # CPU threads for the LLM. 0 = Ollama's default (one per PHYSICAL core).
    # On a 2-vCPU instance (1 core + hyperthread) 2 measured ~12-15% faster.
    llm_threads: int = 0
    # History: 6 messages × 400 chars ≈ the same prompt budget as the old
    # 4 × 600, but remembers one more full exchange (student messages are short).
    history_chars: int = 400         # older history messages are trimmed to this
    # Keep the immediately preceding assistant turn much fuller so follow-ups like
    # "teach me each of it" or "explain point 3" always see the full list just shown.
    last_assistant_chars: int = 1600
    rewrite_followups: bool = True   # resolve follow-up questions using history
    # False: follow-ups are searched as "<topic question> <follow-up>" — no LLM
    # call. True: an extra LLM call rewrites them (measured 5-13 s on 2 vCPU).
    llm_rewrite: bool = False
    max_history_turns: int = 6       # user+assistant messages kept as memory

    # ---- Retrieval ----
    fetch_k: int = 25        # candidates from EACH retriever (dense, sparse)
    # Fused candidates sent to the cross-encoder. Measured on the golden set:
    # 30 → MRR 1.00 at 3.0 s p50; 12 → MRR 1.00 at 1.1 s p50. Cost is linear in k.
    rerank_k: int = 12
    top_k: int = 4           # max sources that go into the prompt
    # Prompt budget for sources. Every prompt token costs prefill time on CPU
    # (~70-350 tok/s measured on 2 vCPU). 5,000 chars ≈ 1,250 tokens still
    # fits ~80% of whole course sections (median ~3,000 chars) in one source.
    context_budget_chars: int = 5000
    expand_sections: bool = True     # small-to-big: send whole course sections
    rrf_k: int = 60          # Reciprocal Rank Fusion constant
    # Below this top-1 cross-encoder score, sources are flagged low-confidence
    # (measured: in-scope ≥ -2.85, off-topic ≤ -8). See tutor.is_confident.
    min_rerank_score: float = -6.0

    # ---- API & Auth ----
    # Browser origins allowed to call the API from OTHER sites. The bundled UI is
    # served from the same origin, so a public server can use [] (env: DUK_CORS_ORIGINS='[]').
    cors_origins: list[str] = ["*"]
    # Max chat requests per client IP per minute. 0 = no limit (fine on your laptop;
    # set it on a public server so one visitor or bot can't hog a slow CPU LLM).
    rate_limit_per_minute: int = 0
    # Session lifetime and cookie flags (set DUK_COOKIE_SECURE=true behind HTTPS).
    session_ttl_days: int = 30
    cookie_secure: bool = False
    # Timeout for Ollama HTTP calls (seconds).
    llm_timeout_s: float = 120.0
    # Two-tier retrieval cache (exact normalized + cosine semantic cache).
    cache_max_entries: int = 256
    semantic_cache_threshold: float = 0.96
    # MMR trade-off (1.0 = pure relevance, 0.0 = pure diversity).
    mmr_lambda: float = 0.72


@lru_cache
def get_settings() -> Settings:
    """Create settings once and reuse them (lru_cache makes this a singleton)."""
    return Settings()
