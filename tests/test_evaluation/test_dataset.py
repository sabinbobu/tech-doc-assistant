"""Structural invariants of the gold set; needs no PDFs, so it runs in CI."""

from collections import Counter

from evaluation.dataset import EVALUATION_DATASET
from scripts.fetch_corpus import CORPUS

KEY_TYPES = {
    "question": str,
    "ground_truth": str,
    "category": str,
    "gold_doc": str,
    "gold_pages": list,
    "identifier_heavy": bool,
    "answerable": bool,
    "split": str,
    "table": bool,
}


def test_keys_and_types() -> None:
    for entry in EVALUATION_DATASET:
        assert set(entry) == set(KEY_TYPES), entry["question"]
        for key, expected in KEY_TYPES.items():
            assert isinstance(entry[key], expected), (entry["question"], key)
        assert entry["question"].strip() and entry["ground_truth"].strip()


def test_no_duplicate_questions() -> None:
    counts = Counter(" ".join(e["question"].lower().split()) for e in EVALUATION_DATASET)
    assert [q for q, n in counts.items() if n > 1] == []


def test_gold_docs_are_in_the_corpus_and_all_covered() -> None:
    assert {e["gold_doc"] for e in EVALUATION_DATASET} == {c.filename for c in CORPUS}


def test_gold_pages_match_answerability() -> None:
    for entry in EVALUATION_DATASET:
        pages = entry["gold_pages"]
        assert bool(pages) == entry["answerable"], entry["question"]
        assert all(type(p) is int and p >= 1 for p in pages), entry["question"]
        assert len(set(pages)) == len(pages), entry["question"]


def test_split_values_and_heldout_mix() -> None:
    assert {e["split"] for e in EVALUATION_DATASET} == {"dev", "heldout"}
    heldout = [e for e in EVALUATION_DATASET if e["split"] == "heldout"]
    assert {e["answerable"] for e in heldout} == {True, False}
    assert any(e["table"] and e["answerable"] for e in heldout)
    assert {e["gold_doc"] for e in heldout} == {c.filename for c in CORPUS}
