"""
Application configuration using pydantic-settings.

WHY THIS MATTERS:
In embedded C, you'd have a config.h with #define macros for hardware parameters.
This is the Python equivalent — but smarter. It:
  1. Reads from environment variables (for secrets like API keys)
  2. Has type validation (catches misconfiguration early)
  3. Has defaults (so the app works out of the box for development)
  4. Is centralized (one source of truth, not scattered magic strings)

In production at BMW, you'd never hardcode an API key. This pattern is industry standard.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All application settings in one place.

    Values are loaded in this priority order (highest wins):
    1. Environment variables (e.g., export OPENAI_API_KEY=sk-...)
    2. .env file in project root
    3. Default values defined here

    This is like having a config.h with fallback defaults,
    but environment variables can override at runtime without recompiling.
    """

    model_config = SettingsConfigDict(
        env_file=".env",  # Load from .env file if present
        env_file_encoding="utf-8",
        extra="ignore",  # Don't crash on unknown env vars
    )

    # ── Paths ──
    # Using Path objects instead of strings — they handle OS differences
    # (like forward vs backslash) automatically, similar to how you'd use
    # platform-agnostic path macros in a cross-platform C project.
    project_root: Path = Path(__file__).parent.parent
    data_raw_dir: Path = project_root / "data" / "raw"
    data_processed_dir: Path = project_root / "data" / "processed"
    vectorstore_dir: Path = project_root / "vectorstore"

    # ── LLM Configuration ──
    # We support OpenAI, Anthropic, and OpenRouter (a proxy exposing many
    # providers, including free-tier models, behind one OpenAI-compatible API —
    # see src/generation/llm_client.py).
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

    # ── Chunking Configuration ──
    # These values will make more sense when we build the chunker.
    # For now, think of them as buffer sizes:
    # - chunk_size: how many characters per chunk (like a buffer size)
    # - chunk_overlap: how many characters overlap between chunks
    #   (like a sliding window with overlap to avoid cutting mid-sentence)
    chunk_size: int = 1000
    chunk_overlap: int = 200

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
    #   - Turning reranking off for "simple" queries reverts a measured n=36
    #     win: recall@8 0.967 -> 1.000, MRR 0.800 -> 0.872.
    # The actual fix for the cold-start cost was warming the model at process
    # startup instead — see warm_up() in src/retrieval/rerank.py.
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
    # the index — see src/retrieval/query_rewrite.py.
    #
    # Defaults OFF, unlike reranking_enabled. Measured on this project's own
    # RAGAS eval (see CLAUDE.md-equivalent history / eval_results_*.json):
    # enabling it dropped faithfulness 0.815 -> 0.682 and flipped a
    # previously-correct answer ("what are the two categories of MISRA
    # guidelines" -> Mandatory/Advisory) to a wrong-but-plausible one
    # (Rules/Directives) by stripping question-framing context the rewrite
    # prompt didn't preserve. The code and tests are real and working; it
    # just doesn't have evidence to justify shipping active. Re-evaluate once
    # a larger eval set (Phase 2) can resolve small-sample swings properly.
    query_rewrite_enabled: bool = False

    # Model used for the rewrite call. None reuses llm_model (same provider,
    # same model as answer generation) — rewriting is a much simpler task
    # than generation, so a cheaper/faster model of the same provider is a
    # reasonable override once you have real latency numbers to justify it.
    rewrite_model: str | None = None

    # Max output tokens for a generated answer. 1024 is enough for a lookup
    # answer with citations but truncates a multi-step configuration
    # procedure mid-sentence — synthesis mode (src/retrieval/query_plan.py)
    # requests a larger budget explicitly rather than raising this default,
    # since most questions are still simple lookups that don't need it.
    max_answer_tokens: int = 1024
    synthesis_answer_tokens: int = 3000

    # Classify each question as lookup / procedural / structural and, for
    # procedural questions, decompose it into sub-queries (src/retrieval/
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


# Singleton pattern — one settings instance for the whole app
# In C terms, this is like a global config struct initialized once at startup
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
    OPENAI_API_KEY is required *regardless of llm_provider*, because
    embeddings always go through OpenAI (get_or_create_collection builds an
    OpenAIEmbeddingFunction unconditionally). Setting LLM_PROVIDER=anthropic
    switches answer generation only — retrieval still needs OpenAI. That
    surprises people, so the error message says it outright.

    Raises:
        ConfigError: with an actionable message naming the missing variable.
    """
    missing: list[str] = []

    # Embeddings are unconditionally OpenAI — see the docstring above.
    if not settings.openai_api_key.strip():
        missing.append(
            "OPENAI_API_KEY is required for embeddings, whatever LLM_PROVIDER is set to. "
            "Retrieval embeds every query and every chunk through OpenAI; LLM_PROVIDER "
            "only chooses who writes the answer."
        )

    provider = settings.llm_provider.strip().lower()
    if provider not in _PROVIDER_KEYS:
        raise ConfigError(
            f"LLM_PROVIDER is '{settings.llm_provider}', which is not a known provider. "
            f"Valid values: {', '.join(sorted(_PROVIDER_KEYS))}."
        )

    attr, env_var = _PROVIDER_KEYS[provider]
    if provider != "openai" and not getattr(settings, attr).strip():
        missing.append(f"{env_var} is required because LLM_PROVIDER is '{provider}'.")

    if missing:
        raise ConfigError(
            "Missing configuration:\n\n"
            + "\n\n".join(f"  - {item}" for item in missing)
            + "\n\nCopy .env.example to .env and fill in your key(s):\n"
            "    cp .env.example .env"
        )
