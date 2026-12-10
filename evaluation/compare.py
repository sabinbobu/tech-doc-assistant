"""
Compare retrieval configurations — the fast, free inner loop.

WHY THIS IS SEPARATE FROM evaluate.py:
evaluate.py runs the full pipeline (retrieval + LLM answer generation +
RAGAS's own LLM-judge scoring) — accurate, but slow (~20s) and costs API
credits on every run. That's the right tool for a pre-commit gate, wrong
tool for iterating on a fusion constant or deciding whether a reranker
earns its latency.

This script skips answer generation and RAGAS entirely. It only asks: did
retrieval surface the right page, and how high did it rank? That's answered
deterministically from the hand-labeled gold_pages in evaluation/dataset.py
via evaluation/retrieval_metrics.py — no LLM judge, no generation call,
results in well under a second per question (except the rewrite stage,
which still needs one LLM call per question to produce the rewritten
query — much cheaper than a full RAGAS pass, which also generates AND
judges an answer per question).

RUN WITH:
    uv run python -m evaluation.compare                    # dev split
    uv run python -m evaluation.compare --split heldout
    uv run python -m evaluation.compare --answers          # also costs LLM calls

Requires OPENAI_API_KEY (embedding calls) and a populated vector store
(see scripts/reingest.py).
"""

import argparse
import logging

from evaluation.answer_metrics import (
    abstention_scores,
    bootstrap_ci,
    citation_correctness,
    says_not_covered,
)
from evaluation.dataset import EVALUATION_DATASET
from evaluation.retrieval_metrics import per_question_scores
from evaluation.run_record import RESULTS_DIR, ROUTER_MODELS, run_metadata, write_result
from techdoc.config import settings
from techdoc.embedding.vector_store import query_collection
from techdoc.generation.generator import generate_answer
from techdoc.retrieval.query_rewrite import rewrite_query
from techdoc.retrieval.rerank import rerank

# Quiet by design — this script's own summary table is the output, not logs
# from the pipeline it's driving.
logging.basicConfig(level=logging.WARNING)


def _retrieve_hybrid(question: str, candidate_k: int, top_k: int) -> list[dict]:
    """Current main: hybrid (BM25 + vector, RRF-fused) search, no reranking."""
    candidates = query_collection(question, n_results=candidate_k)
    return candidates[:top_k]


def _retrieve_hybrid_rerank(question: str, candidate_k: int, top_k: int) -> list[dict]:
    """Shipped default: hybrid search, cross-encoder reranked down to top_k."""
    candidates = query_collection(question, n_results=candidate_k)
    return rerank(question, candidates, top_k=top_k)


def _retrieve_hybrid_rerank_rewrite(question: str, candidate_k: int, top_k: int) -> list[dict]:
    """Everything on: query rewriting feeds retrieval, then reranking.
    Shipped with query_rewrite_enabled=False by default — see src/techdoc/config.py
    for why (measured regression). Still useful here to re-check that
    finding whenever the rewrite prompt changes."""
    search_query, _identifiers = rewrite_query(question)
    candidates = query_collection(search_query, n_results=candidate_k)
    return rerank(question, candidates, top_k=top_k)


# Cumulative stages, matching the sequence this project's own RAGAS history
# was measured in (see src/techdoc/config.py's query_rewrite_enabled comment) — each
# stage adds one capability on top of the last, so a regression is
# attributable to the stage that introduced it.
STAGES = {
    "hybrid": _retrieve_hybrid,
    "hybrid+rerank": _retrieve_hybrid_rerank,
    "hybrid+rerank+rewrite": _retrieve_hybrid_rerank_rewrite,
}


def select_split(dataset: list[dict], split: str) -> list[dict]:
    """Entries with no split key predate the held-out set, so they are dev."""
    return [d for d in dataset if split == "all" or d.get("split", "dev") == split]


def run_stage(
    stage_fn, dataset: list[dict], candidate_k: int, top_k: int
) -> dict[str, list[float]]:
    """Run one retrieval stage over every question in `dataset` and score each."""
    results = []
    for item in dataset:
        retrieved = stage_fn(item["question"], candidate_k, top_k)
        results.append((retrieved, item["gold_doc"], item["gold_pages"]))
    return per_question_scores(results, k=top_k)


def _stats(values: list[float]) -> dict[str, float]:
    low, high = bootstrap_ci(values)
    return {"mean": sum(values) / len(values), "ci_low": low, "ci_high": high}


def _cell(stats: dict[str, float]) -> str:
    return f"{stats['mean']:.3f} [{stats['ci_low']:.3f}, {stats['ci_high']:.3f}]"


def _print_row(label: str, scores: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    stats = {m: _stats(scores[m]) for m in ("recall_at_k", "mrr", "ndcg_at_k")}
    cells = "".join(f"{_cell(s):>23}" for s in stats.values())
    print(f"{label:<24}{cells}")
    return stats


def run_answers(dataset: list[dict]) -> dict:
    """Generate an answer per question and score abstention and citations."""
    pairs: list[tuple[bool, bool]] = []
    broad_pairs: list[tuple[bool, bool]] = []
    citation_scores: list[float] = []
    failed = 0
    for item in dataset:
        # One rate-limited call must not discard the calls already paid for.
        try:
            answer = generate_answer(item["question"])
        except Exception as exc:
            logging.warning("generation failed for %r: %s", item["question"], exc)
            failed += 1
            continue
        answerable = item.get("answerable", True)
        pairs.append((answerable, answer.has_answer))
        broad_pairs.append((answerable, answer.has_answer and not says_not_covered(answer.answer)))
        sources = [
            {"source_filename": s.source_filename, "page_number": s.page_number, "text": s.text}
            for s in answer.sources
        ]
        score = citation_correctness(answer.answer, sources)
        if answer.has_answer and score is not None:
            citation_scores.append(score)

    print(f"\nAnswers ({len(pairs)} generated, {failed} failed):")
    abstention = None
    if any(not answerable for answerable, _ in pairs):
        abstention = {}
        for label, measured in (("strict", pairs), ("broad", broad_pairs)):
            scores = abstention[label] = abstention_scores(measured)
            cells = "  ".join(f"{k}={v:.3f}" for k, v in scores.items())
            print(f"  abstention ({label}): {cells}")
    elif all(item.get("answerable", True) for item in dataset):
        print("  abstention: not measured (split has no unanswerable questions)")
    else:
        print("  abstention: not measured (no unanswerable question got a response)")
    citation = None
    if citation_scores:
        citation = {**_stats(citation_scores), "n": len(citation_scores)}
        print(
            f"  citation correctness: {citation['mean']:.3f} (n={citation['n']} cited answers, "
            f"95% CI [{citation['ci_low']:.3f}, {citation['ci_high']:.3f}])"
        )
    else:
        print("  citation correctness: not measured (no cited answers)")
    return {
        "generated": len(pairs),
        "failed": failed,
        "abstention": abstention,
        "citation_correctness": citation,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval configurations.")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument(
        "--answers",
        action="store_true",
        help="also generate answers and score abstention/citations (costs LLM calls)",
    )
    args = parser.parse_args(argv)

    selected = select_split(EVALUATION_DATASET, args.split)
    dataset = [d for d in selected if d.get("answerable", True)]
    # Taken before the run, so it names the code that produced the numbers.
    metadata = run_metadata(selected, args.split)
    # Retrieval alone calls no LLM, whatever model .env names.
    llm_models = []
    if args.answers:
        llm_models.append(settings.llm_model)
        if settings.query_planning_enabled:
            llm_models.append(settings.query_plan_model or settings.llm_model)
    if settings.query_rewrite_enabled:
        llm_models.append(settings.rewrite_model or settings.llm_model)
    metadata["reproducible"] = not ROUTER_MODELS.intersection(llm_models)
    retrieval: dict = {}
    if not dataset:
        print(f"No answerable questions in split '{args.split}' — retrieval not measured.")
    else:
        retrieval = _retrieval_report(dataset, args.split)

    answers = run_answers(selected) if args.answers else None
    payload = {"metadata": metadata, "retrieval": retrieval, "answers": answers}
    write_result(f"compare_{args.split}", payload, RESULTS_DIR)


def _retrieval_report(dataset: list[dict], split: str) -> dict[str, dict[str, dict[str, float]]]:
    top_k = settings.retrieval_top_k
    candidate_k = max(settings.retrieval_candidate_k, top_k)

    print(
        f"\nComparing retrieval configs over {len(dataset)} answerable questions "
        f"(split={split}, top_k={top_k}, candidate_k={candidate_k}; mean [95% bootstrap CI])\n"
    )
    header = "".join(f"{name:>23}" for name in ("recall@k", "mrr", "ndcg@k"))
    print(f"{'stage':<24}{header}")
    print("-" * 93)

    keys = {"recall_at_k": f"recall@{top_k}", "mrr": "mrr", "ndcg_at_k": f"ndcg@{top_k}"}
    report = {}
    for stage_name, stage_fn in STAGES.items():
        # With the flag off rewrite_query returns the question unchanged, so the
        # row would copy hybrid+rerank and read as "rewriting changes nothing".
        if stage_name.endswith("+rewrite") and not settings.query_rewrite_enabled:
            print(f"{stage_name:<24}skipped (QUERY_REWRITE_ENABLED is off)")
            continue
        stats = _print_row(stage_name, run_stage(stage_fn, dataset, candidate_k, top_k))
        report[stage_name] = {keys[metric]: value for metric, value in stats.items()}

    # Does BM25's exact-term matching actually help identifier-heavy
    # questions (rule numbers, defined category names, spec values) more
    # than general ones, as the theory predicts? Measured on the shipped
    # default (hybrid+rerank), not the experimental rewrite stage.
    identifier_heavy = [d for d in dataset if d.get("identifier_heavy")]
    general = [d for d in dataset if not d.get("identifier_heavy")]
    table = [d for d in dataset if d.get("table")]
    non_table = [d for d in dataset if not d.get("table")]

    print("\nBy question type (hybrid+rerank, the shipped default):")
    for label, subset in [
        ("identifier-heavy", identifier_heavy),
        ("general", general),
        ("table", table),
        ("non-table", non_table),
    ]:
        if not subset:
            print(f"{label + ' (n=0)':<24}not measured")
            continue
        scores = run_stage(_retrieve_hybrid_rerank, subset, candidate_k, top_k)
        stats = _print_row(f"{label} (n={len(subset)})", scores)
        report[f"hybrid+rerank [{label} n={len(subset)}]"] = {
            keys[metric]: value for metric, value in stats.items()
        }
    return report


if __name__ == "__main__":
    main()
