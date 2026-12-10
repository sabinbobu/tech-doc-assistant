"""
Model x prompt matrix: quality, abstention, cost and latency per cell.

Retrieval runs once per question (hybrid search + rerank on the raw question,
no query planning or rewriting) and every cell sees the same passages, so
differences between cells come from the model and the prompt alone.

Quality here is deterministic, with no LLM judge:
  citation correctness   evaluation/answer_metrics.py
  ground-truth overlap   share of the ground truth's content words that appear
                         in the answer. A word-overlap proxy, not correctness:
                         a paraphrase scores low and a wrong answer that reuses
                         the right words scores high.

RUN WITH:
    uv run python -m evaluation.matrix --contexts evaluation/results/contexts.json

--contexts caches retrieved passages, so later runs need no embedding calls.
Delete the file after re-ingesting.
"""

import argparse
import json
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluation.answer_metrics import abstention_scores, citation_correctness, says_not_covered
from evaluation.dataset import EVALUATION_DATASET
from evaluation.run_record import ROUTER_MODELS, run_metadata
from techdoc.config import settings
from techdoc.embedding.vector_store import query_collection
from techdoc.generation.generator import _is_refusal
from techdoc.generation.llm_client import LLMResult, call_llm_with_usage
from techdoc.generation.prompts import SYNTHESIS_SYSTEM_PROMPT, SYSTEM_PROMPT, build_user_prompt
from techdoc.retrieval.rerank import rerank

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"

# USD per million tokens (input, output). A model missing here costs "n/a".
PRICES: dict[tuple[str, str], tuple[float, float]] = {
    ("openai", "gpt-4o-mini"): (0.15, 0.60),
    ("openai", "gpt-4o"): (2.50, 10.00),
    ("anthropic", "claude-haiku-4-5"): (1.00, 5.00),
    ("anthropic", "claude-sonnet-4-6"): (3.00, 15.00),
    ("openrouter", "openrouter/free"): (0.0, 0.0),
    ("openrouter", "openai/gpt-4o-mini"): (0.15, 0.60),
    ("openrouter", "anthropic/claude-haiku-4.5"): (1.00, 5.00),
}
PRICES_AS_OF = {
    "openai": "2026-12-08 (developers.openai.com/api/docs/pricing)",
    "anthropic": "2026-11-03 (Anthropic list price)",
    "openrouter": "2026-12-10 (openrouter.ai/api/v1/models)",
}

PROMPTS = {"system": SYSTEM_PROMPT, "synthesis": SYNTHESIS_SYSTEM_PROMPT}
PROVIDERS = ("openai", "anthropic", "openrouter")
DEFAULT_MODELS = [
    "openai:gpt-4o-mini",
    "anthropic:claude-haiku-4-5",
    "openrouter:openrouter/free",
]

# A dead provider would otherwise be retried once per question.
MAX_CONSECUTIVE_ERRORS = 3

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "is",
        "it",
        "its",
        "not",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "when",
        "which",
        "with",
    }
)


def _redact(error: str) -> str:
    # Result files get committed; provider errors carry account ids and key fragments.
    return re.sub(
        r"""((?:user|org)_id['"]?\s*[:=]\s*['"]?)[^'"\s,}]*"""
        r"|\bsk-[\w*\-]+|\b(?:user|org)[_-](?=[a-z]*[A-Z0-9])[A-Za-z0-9]{6,}",
        r"\1[redacted]",
        error,
    )


def _content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())) - _STOPWORDS


def ground_truth_overlap(answer: str, ground_truth: str) -> float | None:
    """Share of the ground truth's content words found in the answer."""
    expected = _content_words(ground_truth)
    if not expected:
        return None
    # Citation filenames must not count as answer content.
    prose = re.sub(r"\[Source:[^\]]*\]", " ", answer)
    return len(expected & _content_words(prose)) / len(expected)


def select_items(dataset: list[dict], split: str, limit: int | None) -> list[dict]:
    # Entries predating the split / answerable keys are dev and answerable.
    items = [i for i in dataset if split == "all" or i.get("split", "dev") == split]
    return items[:limit] if limit is not None else items


def retrieve(question: str, top_k: int) -> list[dict]:
    candidates = query_collection(question, n_results=max(settings.retrieval_candidate_k, top_k))
    return rerank(question, candidates, top_k=top_k)


def load_or_build_contexts(
    items: list[dict],
    top_k: int,
    cache_path: Path | None,
    retrieve_fn: Callable[[str, int], list[dict]] = retrieve,
) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """
    One retrieval per question, read from and written back to cache_path.

    Returns (contexts by question, retrieval errors by question). Failures are
    not cached, so a later run tries them again.
    """
    contexts: dict[str, list[dict]] = {}
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached["top_k"] != top_k:
            raise ValueError(f"{cache_path} was built with top_k={cached['top_k']}, not {top_k}")
        contexts = cached["contexts"]

    errors: dict[str, str] = {}
    added = False
    for item in items:
        question = item["question"]
        if question in contexts:
            continue
        try:
            chunks = retrieve_fn(question, top_k)
        except Exception as exc:
            logger.warning(f"Retrieval failed for '{question}': {exc}")
            errors[question] = _redact(f"retrieval failed: {exc}")
            continue
        if not chunks:
            errors[question] = "retrieval returned nothing (empty index?)"
            continue
        contexts[question] = chunks
        added = True

    if cache_path and added:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"top_k": top_k, "contexts": contexts}, indent=2))
    return contexts, errors


def price_for(provider: str, model: str) -> tuple[float, float] | None:
    if provider == "openrouter" and model.endswith(":free"):
        return (0.0, 0.0)
    return PRICES.get((provider, model))


def _score(item: dict, chunks: list[dict], result: LLMResult, latency: float) -> dict:
    answerable = item.get("answerable", True)
    has_answer = not _is_refusal(result.text)
    sources = [
        {
            "source_filename": c["metadata"].get("source_filename", "Unknown"),
            "page_number": c["metadata"].get("page_number", 0),
            "text": c["text"],
        }
        for c in chunks
    ]
    return {
        "question": item["question"],
        "answerable": answerable,
        "has_answer": has_answer,
        "says_not_covered": says_not_covered(result.text),
        "answer": result.text,
        "served_by": result.model,
        "latency_s": latency,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "citation_correctness": citation_correctness(result.text, sources),
        "ground_truth_overlap": (
            ground_truth_overlap(result.text, item["ground_truth"]) if answerable else None
        ),
    }


def _mean(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _summarize(rows: list[dict], price: tuple[float, float] | None) -> dict:
    cost: float | str = "n/a"
    if (
        price
        and rows
        and all(r["input_tokens"] is not None and r["output_tokens"] is not None for r in rows)
    ):
        cost = sum(r["input_tokens"] * price[0] + r["output_tokens"] * price[1] for r in rows) / (
            len(rows) * 1_000_000
        )

    # With no unanswerable question there is nothing to abstain on, and the
    # zeros abstention_scores returns would read as total failure.
    pairs = [(r["answerable"], r["has_answer"]) for r in rows]
    broad = [(r["answerable"], r["has_answer"] and not r["says_not_covered"]) for r in rows]
    measurable = any(not a for a, _ in pairs)
    abstention = abstention_scores(pairs) if measurable else None
    abstention_broad = abstention_scores(broad) if measurable else None

    latencies = [r["latency_s"] for r in rows]
    return {
        "citation_correctness": _mean([r["citation_correctness"] for r in rows]),
        "citation_scored_n": sum(r["citation_correctness"] is not None for r in rows),
        "ground_truth_overlap": _mean([r["ground_truth_overlap"] for r in rows]),
        "abstention": abstention,
        "abstention_broad": abstention_broad,
        "usd_per_query": cost,
        "latency_p50_s": float(np.percentile(latencies, 50)) if latencies else None,
        "latency_p95_s": float(np.percentile(latencies, 95)) if latencies else None,
    }


def run_cell(
    provider: str,
    model: str,
    prompt_name: str,
    items: list[dict],
    contexts: dict[str, list[dict]],
    retrieval_errors: dict[str, str],
    offset: int = 0,
    total: int | None = None,
) -> dict:
    """Run one model + prompt over every item. Never raises on a provider failure."""
    rows: list[dict] = []
    errors: list[dict] = []
    max_tokens = (
        settings.synthesis_answer_tokens
        if prompt_name == "synthesis"
        else settings.max_answer_tokens
    )

    if not getattr(settings, f"{provider}_api_key").strip():
        errors.append({"question": None, "error": f"{provider.upper()}_API_KEY is not set"})
    else:
        consecutive = 0
        for number, item in enumerate(items, offset + 1):
            # Counted across all cells, so a watcher reads progress of the whole run.
            logger.info(f"question {number}/{total or len(items)}")
            question = item["question"]
            if question not in contexts:
                error = retrieval_errors.get(question, "no context")
                errors.append({"question": question, "error": error})
                continue
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                error = f"skipped after {MAX_CONSECUTIVE_ERRORS} consecutive failures"
                errors.append({"question": question, "error": error})
                continue
            chunks = contexts[question]
            start = time.perf_counter()
            try:
                result = call_llm_with_usage(
                    PROMPTS[prompt_name],
                    build_user_prompt(question, chunks),
                    max_tokens,
                    model=model,
                    provider=provider,
                )
                latency = time.perf_counter() - start
                if not result.text.strip():
                    raise RuntimeError("the model returned no text")
            except Exception as exc:
                consecutive += 1
                error = _redact(f"{type(exc).__name__}: {exc}")
                errors.append({"question": question, "error": error})
                continue
            consecutive = 0
            rows.append(_score(item, chunks, result, latency))

    status = "failed" if not rows else "ok" if len(rows) == len(items) else "partial"
    return {
        "provider": provider,
        "model": model,
        "prompt": prompt_name,
        "status": status,
        "n_ok": len(rows),
        "n_total": len(items),
        "served_by": sorted({r["served_by"] for r in rows}),
        **_summarize(rows, price_for(provider, model)),
        "errors": errors,
        "rows": rows,
    }


def markdown_table(cells: list[dict]) -> str:
    def num(value: float | str | None, spec: str = ".2f") -> str:
        if value is None:
            return "n/a"
        return value if isinstance(value, str) else format(value, spec)

    def prf(scores: dict | None) -> str:
        if not scores:
            return "n/a"
        return "/".join(num(scores[k]) for k in ("precision", "recall", "f1"))

    lines = [
        "| model | prompt | status | ok/n | citation correctness (n) | ground-truth overlap "
        "| abstention strict P/R/F1 | abstention broad P/R/F1 | $/query | p50 s | p95 s "
        "| first error |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        error = c["errors"][0]["error"] if c["errors"] else ""
        error = " ".join(error.split()).replace("|", "/")[:100]
        lines.append(
            f"| {c['provider']}:{c['model']} | {c['prompt']} | {c['status']} "
            f"| {c['n_ok']}/{c['n_total']} "
            f"| {num(c['citation_correctness'])} ({c['citation_scored_n']}) "
            f"| {num(c['ground_truth_overlap'])} | {prf(c['abstention'])} "
            f"| {prf(c['abstention_broad'])} "
            f"| {num(c['usd_per_query'], '.6f')} | {num(c['latency_p50_s'])} "
            f"| {num(c['latency_p95_s'])} | {error} |"
        )
    return "\n".join(lines)


def _model_spec(spec: str) -> tuple[str, str]:
    # Split on the first colon only: OpenRouter slugs contain their own (":free").
    provider, _, model = spec.partition(":")
    # call_llm sends unknown providers to OpenAI, which would mislabel a cell.
    if provider not in PROVIDERS or not model:
        raise argparse.ArgumentTypeError(
            f"'{spec}' is not provider:model with provider in {', '.join(PROVIDERS)}"
        )
    return provider, model


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Run the model x prompt matrix.")
    parser.add_argument(
        "--models",
        nargs="+",
        type=_model_spec,
        default=[_model_spec(m) for m in DEFAULT_MODELS],
        metavar="PROVIDER:MODEL",
    )
    parser.add_argument("--prompts", nargs="+", choices=list(PROMPTS), default=list(PROMPTS))
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--limit", type=int, help="first N questions of the split")
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--contexts", type=Path, help="JSON cache of retrieved passages")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    items = select_items(EVALUATION_DATASET, args.split, args.limit)
    if not items:
        parser.error(f"no questions in split '{args.split}'")
    metadata = run_metadata(items, args.split)
    # Retrieval here calls no LLM, so the .env model plays no part in the run.
    metadata["llm_provider"] = metadata["llm_model"] = None
    metadata["models"] = [f"{provider}:{model}" for provider, model in args.models]
    metadata["reproducible"] = not any(model in ROUTER_MODELS for _, model in args.models)
    contexts, retrieval_errors = load_or_build_contexts(items, args.top_k, args.contexts)

    cells = []
    total = len(args.models) * len(args.prompts) * len(items)
    for provider, model in args.models:
        for prompt_name in args.prompts:
            logger.info(f"Running {provider}:{model} / {prompt_name} on {len(items)} questions")
            cells.append(
                run_cell(
                    provider,
                    model,
                    prompt_name,
                    items,
                    contexts,
                    retrieval_errors,
                    offset=len(cells) * len(items),
                    total=total,
                )
            )

    now = datetime.now()
    report = {
        "timestamp": now.isoformat(timespec="seconds"),
        "split": args.split,
        "limit": args.limit,
        "n_questions": len(items),
        "top_k": args.top_k,
        "contexts_file": str(args.contexts) if args.contexts else None,
        "prices_as_of": PRICES_AS_OF,
        "latency_note": "wall clock per call, including any SDK retries",
        "cells": cells,
        "metadata": metadata,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"matrix_{now:%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2))

    print(markdown_table(cells))
    print(f"\nWritten to {path}")
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "openai", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    main()
