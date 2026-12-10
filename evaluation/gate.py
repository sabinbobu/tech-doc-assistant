"""
Offline retrieval regression gate for CI.

Runs the real BM25 keyword search (techdoc.embedding.vector_store) over a
small committed fixture corpus and fails when recall drops below the
threshold stored with the questions. No API key, no vector store, no model.

It covers tokenization and BM25 ranking only: embeddings, rank fusion and
reranking are not exercised.

RUN WITH:
    uv run python -m evaluation.gate
"""

import json
import sys
from pathlib import Path

from evaluation.retrieval_metrics import recall_at_k
from techdoc.embedding import vector_store

FIXTURES = Path(__file__).parent / "fixtures"


class _FixtureCollection:
    """The one Chroma method keyword search calls, backed by the fixture file."""

    def __init__(self, chunks: list[dict]):
        self._chunks = chunks

    def get(self, include: list[str], where: dict | None = None) -> dict:
        return {
            "documents": [c["text"] for c in self._chunks],
            "metadatas": [
                {"source_filename": c["source_filename"], "page_number": c["page_number"]}
                for c in self._chunks
            ],
        }


def main() -> int:
    chunks = json.loads((FIXTURES / "corpus.json").read_text(encoding="utf-8"))
    spec = json.loads((FIXTURES / "questions.json").read_text(encoding="utf-8"))
    collection = _FixtureCollection(chunks)
    k = spec["k"]

    hits = []
    for item in spec["questions"]:
        retrieved = vector_store._keyword_search(
            collection,  # type: ignore[arg-type]
            item["question"],
            k,
            None,
        )
        hit = recall_at_k(retrieved, item["gold_doc"], item["gold_pages"], k)
        if not hit:
            print(f"miss: {item['question']}")
        hits.append(hit)

    recall = sum(hits) / len(hits)
    passed = recall >= spec["min_recall"]
    print(
        f"{'PASS' if passed else 'FAIL'}: BM25 recall@{k} = {recall:.3f} "
        f"(threshold {spec['min_recall']:.3f}, n={len(hits)})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
