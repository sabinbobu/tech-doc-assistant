import json
from types import SimpleNamespace

import pytest

from evaluation import compare

DATASET = [
    {"question": "legacy", "gold_doc": "a.pdf", "gold_pages": [1]},
    {"question": "held", "gold_doc": "a.pdf", "gold_pages": [2], "split": "heldout", "table": True},
    {
        "question": "nope",
        "gold_doc": "a.pdf",
        "gold_pages": [],
        "split": "heldout",
        "answerable": False,
    },
]


def _chunk(page):
    return {"metadata": {"source_filename": "a.pdf", "page_number": page}}


@pytest.fixture(autouse=True)
def results_dir(tmp_path, monkeypatch):
    # main() always writes a result file; keep test runs out of evaluation/results.
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)


def test_select_split_defaults_missing_split_to_dev():
    assert [d["question"] for d in compare.select_split(DATASET, "dev")] == ["legacy"]
    assert [d["question"] for d in compare.select_split(DATASET, "heldout")] == ["held", "nope"]
    assert len(compare.select_split(DATASET, "all")) == 3


def test_retrieval_report_skips_unanswerable(monkeypatch, capsys):
    asked = []

    def stage(question, candidate_k, top_k):
        asked.append(question)
        return [_chunk(2)]

    monkeypatch.setattr(compare, "EVALUATION_DATASET", DATASET)
    monkeypatch.setattr(compare, "STAGES", {"fake": stage})
    monkeypatch.setattr(compare, "_retrieve_hybrid_rerank", stage)
    compare.main(["--split", "heldout"])

    out = capsys.readouterr().out
    assert "nope" not in asked
    assert "over 1 answerable" in out
    assert "table" in out
    assert "[1.000, 1.000]" in out


def test_answers_report(monkeypatch, capsys):
    def fake_generate(question):
        if question == "nope":
            return SimpleNamespace(has_answer=False, answer="refused", sources=[])
        source = SimpleNamespace(source_filename="a.pdf", page_number=2, text="28 V")
        return SimpleNamespace(
            has_answer=True, answer="28 V [Source: a.pdf, page 2].", sources=[source]
        )

    monkeypatch.setattr(compare, "generate_answer", fake_generate)
    compare.run_answers(DATASET[1:])

    out = capsys.readouterr().out
    assert "precision=1.000  recall=1.000  f1=1.000" in out
    assert "citation correctness: 1.000 (n=1" in out


def test_answers_report_survives_a_failed_question(monkeypatch, capsys):
    def boom(question):
        raise RuntimeError("429")

    monkeypatch.setattr(compare, "generate_answer", boom)
    compare.run_answers(DATASET[:1])

    out = capsys.readouterr().out
    assert "1 failed" in out
    assert "not measured" in out


def test_answers_report_gives_strict_and_broad_abstention(monkeypatch, capsys):
    def fake_generate(question):
        text = "The documentation does not specify it." if question == "nope" else "28 V"
        return SimpleNamespace(has_answer=True, answer=text, sources=[])

    monkeypatch.setattr(compare, "generate_answer", fake_generate)
    compare.run_answers(DATASET[1:])

    out = capsys.readouterr().out
    assert "abstention (strict): precision=0.000  recall=0.000  f1=0.000" in out
    assert "abstention (broad): precision=1.000  recall=1.000  f1=1.000" in out


def test_split_without_unanswerable_questions_says_so(monkeypatch, capsys):
    monkeypatch.setattr(
        compare,
        "generate_answer",
        lambda q: SimpleNamespace(has_answer=True, answer="x", sources=[]),
    )
    compare.run_answers(DATASET[:1])
    assert "split has no unanswerable questions" in capsys.readouterr().out


def test_main_writes_json_even_when_every_generation_fails(tmp_path, monkeypatch):
    def boom(question):
        raise RuntimeError("429")

    monkeypatch.setattr(compare, "EVALUATION_DATASET", DATASET)
    monkeypatch.setattr(compare, "STAGES", {"fake": lambda q, c, k: [_chunk(2)]})
    monkeypatch.setattr(compare, "_retrieve_hybrid_rerank", lambda q, c, k: [_chunk(2)])
    monkeypatch.setattr(compare, "generate_answer", boom)
    compare.main(["--split", "all", "--answers"])

    [path] = tmp_path.glob("compare_all_*.json")
    report = json.loads(path.read_text())
    assert report["answers"] == {
        "generated": 0,
        "failed": len(DATASET),
        "abstention": None,
        "citation_correctness": None,
    }
    assert report["metadata"]["n_questions"] == len(DATASET)
    k = compare.settings.retrieval_top_k
    assert set(report["retrieval"]["fake"]) == {f"recall@{k}", "mrr", f"ndcg@{k}"}
    assert set(report["retrieval"]["fake"]["mrr"]) == {"mean", "ci_low", "ci_high"}


def _run_main(monkeypatch, tmp_path, argv):
    monkeypatch.setattr(compare, "EVALUATION_DATASET", DATASET)
    monkeypatch.setattr(compare, "STAGES", {"fake": lambda q, c, k: [_chunk(2)]})
    monkeypatch.setattr(compare, "_retrieve_hybrid_rerank", lambda q, c, k: [_chunk(2)])
    monkeypatch.setattr(
        compare,
        "generate_answer",
        lambda q: SimpleNamespace(has_answer=True, answer="x", sources=[]),
    )
    compare.main(argv)
    [path] = tmp_path.glob("compare_*.json")
    return json.loads(path.read_text())


def test_json_carries_the_question_type_subsets(tmp_path, monkeypatch, capsys):
    report = _run_main(monkeypatch, tmp_path, ["--split", "all"])

    k = compare.settings.retrieval_top_k
    for key in ("general n=2", "table n=1", "non-table n=1"):
        row = report["retrieval"][f"hybrid+rerank [{key}]"]
        assert set(row) == {f"recall@{k}", "mrr", f"ndcg@{k}"}
        assert set(row["mrr"]) == {"mean", "ci_low", "ci_high"}
    # DATASET has no identifier-heavy question, so there is nothing to store.
    assert not any("identifier-heavy" in key for key in report["retrieval"])
    assert "non-table (n=1)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv,rewrite,reproducible",
    [([], False, True), ([], True, False), (["--answers"], False, False)],
    ids=["retrieval_only", "rewrite_calls_the_llm", "answers_call_the_llm"],
)
def test_reproducibility_depends_on_whether_an_llm_is_called(
    tmp_path, monkeypatch, argv, rewrite, reproducible
):
    monkeypatch.setattr(compare.settings, "llm_model", "openrouter/free")
    monkeypatch.setattr(compare.settings, "query_rewrite_enabled", rewrite)
    monkeypatch.setattr(compare.settings, "rewrite_model", None)

    report = _run_main(monkeypatch, tmp_path, argv)

    assert report["metadata"]["reproducible"] is reproducible
