"""
Application configuration using pydantic-settings.

Every tunable lives here: read from environment variables / .env, type-validated
at startup, with defaults that let the package import cleanly in tests and CI
without secrets. Secrets are never hardcoded.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All application settings in one place.

    Values are loaded in this priority order (highest wins):
    1. Environment variables (e.g., export OPENAI_API_KEY=sk-...)
    2. .env file in project root
    3. Default values defined here
    """

    model_config = SettingsConfigDict(
        env_file=".env",  # Load from .env file if present
        env_file_encoding="utf-8",
        extra="ignore",  # Don't crash on unknown env vars
    )

    # ── Paths ──
    project_root: Path = Path(__file__).resolve().parents[2]
    data_raw_dir: Path = project_root / "data" / "raw"
    data_processed_dir: Path = project_root / "data" / "processed"
    vectorstore_dir: Path = project_root / "vectorstore"

    # ── LLM Configuration ──
    # We support OpenAI, Anthropic, and OpenRouter (a proxy exposing many
    # providers, including free-tier models, behind one OpenAI-compatible API —
    # see src/techdoc/generation/llm_client.py).
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    openrouter_api_key: str = ""

    # Which LLM to use for answer generation
    # "gpt-4o-mini" is cheap and good for development
    # "claude-sonnet-4-5-20250514" for Anthropic
    # For "openrouter", llm_model must be an OpenRouter model slug, e.g.
    # "deepseek/deepseek-chat-v3.1:free" — see https://openrouter.ai/models
    llm_provider: str = "openai"  # "openai", "anthropic", or "openrouter"
    llm_model: str = "gpt-4o-mini"

    # ── Embedding Configuration ──
    # The embedding model converts text → vectors
    # "text-embedding-3-small" is OpenAI's efficient model
    # Good balance of quality vs cost for development
    embedding_model: str = "text-embedding-3-small"
    # "openai" or "openrouter". Separate from llm_provider so switching who
    # writes the answer never silently changes where the index is embedded.
    embedding_provider: str = "openai"

    # ── Chunking Configuration ──
    # These values will make more sense when we build the chunker.
    # For now, think of them as buffer sizes:
    # - chunk_size: how many characters per chunk (like a buffer size)
    # - chunk_overlap: how many characters overlap between chunks
    #   (like a sliding window with overlap to avoid cutting mid-sentence)
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Index detected PDF tables as extra markdown chunks (ingestion/tables.py).
    # On since 2026-12-10: dev table-question MRR 0.730 -> 0.790 (n=15,
    # intervals overlap), recall@8 unchanged. See docs/DECISIONS.md.
    # Changing it only takes effect after re-ingesting.
    table_extraction_enabled: bool = True

    # ── Retrieval Configuration ──
    # How many chunks to retrieve per query
    # Like "top N search results" — too few misses context, too many adds noise
    retrieval_top_k: int = 8

    # How many candidates to pull from hybrid search BEFORE reranking.
    # Must be >= retrieval_top_k — the reranker can only pick from what it's
    # handed. Wider than top_k on purpose: RRF's top-8 by rank isn't
    # necessarily the reranker's top-8 by actual relevance, so we give it a
    # bigger pool to re-sort. Like oversampling an ADC before decimating —
    # you want more raw samples than your final output rate.
    retrieval_candidate_k: int = 20

    # Cross-encoder model for reranking. Runs locally via sentence-transformers,
    # no API key, no network call per query (one-time download on first use).
    #
    # Benchmarked on this project's dev machine (Intel Mac, CPU-only torch —
    # see pyproject.toml's required-environments): BAAI/bge-reranker-v2-m3
    # (568M params) took 11.7s to score 30 candidates — unusable in an
    # interactive app. ms-marco-MiniLM-L6-v2 (22M params) does the same job
    # in ~1s with no meaningful quality loss for this corpus's English,
    # short-passage technical documents. Bigger cross-encoders earn their
    # cost on harder ranking problems; this one doesn't need it.
    #
    # WARM VS COLD — read this before "optimizing" the reranker from a trace.
    # Re-measured 2026-09-02 with Opik tracing in place:
    #     model load (once per process) ... 12,411 ms
    #     rerank, 20 candidates, warm .....    296 ms
    #     rerank, 10 candidates, warm .....    259 ms
    # The load is ~40x the per-query cost, so a trace taken on a cold process
    # shows a ~9s `rerank` span that is almost entirely model load. That number
    # is genuinely misleading: reading it as steady-state makes the reranker
    # look like 54% of end-to-end latency when warm it is closer to 6%.
    #
    # Consequences, all measured rather than argued:
    #   - Shrinking the candidate pool 20 -> 10 saves 37 ms and costs recall.
    #     retrieval_candidate_k stays 20.
    #   - A faster local model (FlashRank et al.) could only ever win back part
    #     of 296 ms, while doing nothing about the 12.4s that caused the number.
    #   - An API reranker (Cohere / Jina / Voyage) would ADD network latency, a
    #     key, and per-query cost to an operation that is currently local, free
    #     and offline-capable. Strictly worse on every axis this project cares
    #     about.
    #   - Turning reranking off for "simple" queries reverts a measured n=30
    #     win: recall@8 0.967 -> 1.000, MRR 0.800 -> 0.872.
    # The actual fix for the cold-start cost was warming the model at process
    # startup instead — see warm_up() in src/techdoc/retrieval/rerank.py.
    #
    # One more trap, also measured: inference latency decays with process IDLE
    # time. After 5s idle a rerank takes 300ms; after 12s idle, 1,386ms; the
    # call right after that, 302ms again. rerank always runs just after
    # plan_query's LLM call has blocked for seconds, so a traced `rerank` span
    # of ~1.3s is the healthy steady state in the real pipeline — 300ms is only
    # reachable in a tight benchmark loop. Don't read the gap as a regression.
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # Kill switch — if the reranker model fails to load (e.g. torch not
    # installed, offline environment), retrieval must still work. Set False
    # to skip reranking and use the hybrid search order as-is.
    reranking_enabled: bool = True

    # Rewrite the user's question into a cleaner search query before it hits
    # the index — see src/techdoc/retrieval/query_rewrite.py.
    #
    # Defaults OFF, unlike reranking_enabled. On an n=8 RAGAS run, faithfulness
    # was 0.815 without it and 0.682 with it, and retrieval metrics showed no
    # gain. The evidence for the drop is weak (small sample, judge variance,
    # contexts scored were not the ones the model saw): see
    # docs/query-rewriting-made-my-rag-worse.md. It stays off because nothing
    # has shown it helps. Re-measure on the larger eval set before enabling.
    query_rewrite_enabled: bool = False

    # Model used for the rewrite call. None reuses llm_model (same provider,
    # same model as answer generation) — rewriting is a much simpler task
    # than generation, so a cheaper/faster model of the same provider is a
    # reasonable override once you have real latency numbers to justify it.
    rewrite_model: str | None = None

    # Max output tokens for a generated answer. 1024 is enough for a lookup
    # answer with citations but truncates a multi-step configuration
    # procedure mid-sentence — synthesis mode (src/techdoc/retrieval/query_plan.py)
    # requests a larger budget explicitly rather than raising this default,
    # since most questions are still simple lookups that don't need it.
    max_answer_tokens: int = 1024
    synthesis_answer_tokens: int = 3000

    # Output budget for docs_extract_specs: one JSON object per table row.
    # Truncated JSON fails validation, so this errs high.
    spec_extraction_max_tokens: int = 6000

    # Classify each question as lookup / procedural / structural and, for
    # procedural questions, decompose it into sub-queries (src/techdoc/retrieval/
    # query_plan.py). Unlike query_rewrite_enabled, this defaults ON — it's
    # not an optional optimization measured to regress something that
    # already worked, it's the actual fix for two concrete, verified
    # failures ("guide me step by step to configure X" and "list the table
    # of contents" both used to refuse outright). Degrades to lookup mode
    # with the raw question on any failure — routing must never break
    # retrieval, same philosophy as reranking_enabled and query_rewrite_enabled.
    query_planning_enabled: bool = True

    # Model for the classification/decomposition call. None reuses llm_model.
    query_plan_model: str | None = None

    # ── Public demo ──
    # Hides PDF upload (strangers must not add to a shared index or spend
    # embedding credits) and keeps provider error text off the page.
    demo_mode: bool = False

    # Questions the Streamlit app answers per UTC day, across all visitors.
    # 0 means no limit. The count is a SQLite file, so it survives app restarts
    # but not a rebuilt container: it is no substitute for a spending limit on
    # the provider account.
    demo_daily_question_limit: int = Field(default=0, ge=0)
    demo_budget_file: Path = data_processed_dir / "question_budget.db"


# One settings instance for the whole process.
settings = Settings()


class ConfigError(RuntimeError):
    """
    Raised when the app is started without the credentials it needs.

    A distinct type, not a bare RuntimeError, so entry points can catch
    exactly this and render a setup message instead of a stack trace —
    without also swallowing genuine runtime failures.
    """


# Which key each provider needs, beyond the always-required OpenAI one.
# Kept as data rather than an if/elif chain so adding a provider is a
# one-line change here and in llm_client.py, not a control-flow edit.
_PROVIDER_KEYS = {
    "openai": ("openai_api_key", "OPENAI_API_KEY"),
    "anthropic": ("anthropic_api_key", "ANTHROPIC_API_KEY"),
    "openrouter": ("openrouter_api_key", "OPENROUTER_API_KEY"),
}


def validate_runtime_config() -> None:
    """
    Fail fast, and in English, when required API keys are missing.

    WHY THIS EXISTS:
    Every key defaults to "" so the module imports cleanly in tests and CI
    without secrets. The cost of that convenience is that a missing key used
    to surface as a raw 401 from deep inside the embedding call — a stack
    trace naming ChromaDB, which tells a new user nothing about what to fix.

    THE NON-OBVIOUS RULE:
    Embeddings have their own provider (EMBEDDING_PROVIDER, default openai).
    LLM_PROVIDER switches answer generation only, so with the default,
    OPENAI_API_KEY is still required even when another provider answers.

    Raises:
        ConfigError: with an actionable message naming the missing variable.
    """
    missing: list[str] = []

    embedder = settings.embedding_provider.strip().lower()
    if embedder not in ("openai", "openrouter"):
        raise ConfigError(
            f"EMBEDDING_PROVIDER is '{settings.embedding_provider}'. "
            "Valid values: openai, openrouter."
        )
    embed_attr, embed_env_var = _PROVIDER_KEYS[embedder]
    if not getattr(settings, embed_attr).strip():
        missing.append(
            f"{embed_env_var} is required for embeddings (EMBEDDING_PROVIDER is "
            f"'{embedder}'), whatever LLM_PROVIDER is set to."
        )

    provider = settings.llm_provider.strip().lower()
    if provider not in _PROVIDER_KEYS:
        raise ConfigError(
            f"LLM_PROVIDER is '{settings.llm_provider}', which is not a known provider. "
            f"Valid values: {', '.join(sorted(_PROVIDER_KEYS))}."
        )

    attr, env_var = _PROVIDER_KEYS[provider]
    if provider != embedder and not getattr(settings, attr).strip():
        missing.append(f"{env_var} is required because LLM_PROVIDER is '{provider}'.")

    if missing:
        raise ConfigError(
            "Missing configuration:\n\n"
            + "\n\n".join(f"  - {item}" for item in missing)
            + "\n\nCopy .env.example to .env and fill in your key(s):\n"
            "    cp .env.example .env"
        )
