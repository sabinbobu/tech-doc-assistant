import json
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import evaluate

DATASET = [
    {"question": "legacy"},
    {"question": "held", "split": "heldout"},
    {"question": "nope", "split": "dev", "answerable": False},
]


def _questions(split):
    return [d["question"] for d in evaluate.select_questions(DATASET, split)]


def test_select_questions_never_includes_unanswerable():
    assert _questions("dev") == ["legacy"]
    assert _questions("heldout") == ["held"]
    assert _questions("all") == ["legacy", "held"]


def test_main_defaults_to_dev(monkeypatch):
    monkeypatch.setattr("evaluation.dataset.EVALUATION_DATASET", DATASET)
    with (
        patch.object(evaluate, "load_dotenv"),
        patch.object(evaluate, "collect_rag_outputs") as collect,
        patch.object(evaluate, "run_ragas_evaluation"),
        patch.object(evaluate, "save_results"),
        patch.object(evaluate, "print_report"),
    ):
        evaluate.main([])

    assert [d["question"] for d in collect.call_args.args[0]] == ["legacy"]


def test_contexts_are_the_passages_the_model_saw():
    answer = SimpleNamespace(
        answer="a", has_answer=True, mode="lookup", sources=[SimpleNamespace(text="seen")]
    )
    with patch("techdoc.generation.generator.generate_answer", return_value=answer):
        samples = evaluate.collect_rag_outputs([{"question": "q", "ground_truth": "g"}])

    assert samples[0]["contexts"] == ["seen"]


def test_saved_results_carry_the_run_metadata(tmp_path):
    scores = {"faithfulness": [1.0], "answer_relevancy": [1.0], "context_precision": [1.0]}

    path = evaluate.save_results([], scores, tmp_path, split="heldout", dataset=DATASET)

    meta = json.loads(path.read_text())["metadata"]
    assert (meta["split"], meta["n_questions"]) == ("heldout", len(DATASET))
    assert meta["judge_model"] == "gpt-4o-mini"


def test_one_failed_judgment_does_not_erase_a_metric(tmp_path, capsys):
    nan = float("nan")
    samples = [
        {"question": q, "category": "c", "has_answer": True, "answer": "a", "contexts": ["x"]}
        for q in ("q1", "q2")
    ]
    scores = {
        "faithfulness": [1.0, 0.5],
        "answer_relevancy": [1.0, 1.0],
        "context_precision": [0.8, nan],
    }

    text = evaluate.save_results(samples, scores, tmp_path).read_text()
    evaluate.print_report(scores, samples)

    report = json.loads(text)
    assert "NaN" not in text
    assert report["scores"]["context_precision"] == 0.8
    assert report["scored"] == {"faithfulness": 2, "answer_relevancy": 2, "context_precision": 1}
    assert [q["context_precision"] for q in report["per_question"]] == [0.8, None]
    assert "1 of 2 judgments failed" in capsys.readouterr().out


def test_a_metric_with_no_judgments_is_not_reported_as_passing(tmp_path, capsys):
    nan = float("nan")
    scores = {"faithfulness": [nan], "answer_relevancy": [nan], "context_precision": [nan]}
    samples = [
        {"question": "q", "category": "c", "has_answer": True, "answer": "a", "contexts": []}
    ]

    report = json.loads(evaluate.save_results(samples, scores, tmp_path).read_text())
    evaluate.print_report(scores, samples)

    assert report["scores"]["faithfulness"] is None
    assert "All scores above" not in capsys.readouterr().out
