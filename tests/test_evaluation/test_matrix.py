"""Matrix runner tests. Retrieval and providers are mocked."""

import json
from unittest.mock import patch

import pytest

from evaluation import matrix
from techdoc.generation.llm_client import LLMResult

CHUNK = {
    "text": "The supply voltage is 28 V.",
    "metadata": {"citation": "d.pdf, page 7", "page_number": 7, "source_filename": "d.pdf"},
    "distance": 0.1,
}
ITEMS = [
    {"question": "q1", "ground_truth": "supply voltage 28 V", "answerable": True},
    {"question": "q2", "ground_truth": "not in the corpus", "answerable": False},
]
CONTEXTS = {"q1": [CHUNK], "q2": [CHUNK]}
REFUSAL = "The provided documentation does not contain information about this topic."


@pytest.fixture(autouse=True)
def api_keys():
    with (
        patch.object(matrix.settings, "openai_api_key", "k"),
        patch.object(matrix.settings, "anthropic_api_key", ""),
        patch.object(matrix.settings, "openrouter_api_key", "k"),
    ):
        yield


def _fake_llm(system, user, max_tokens, model, provider):
    text = REFUSAL if "q2" in user else "The supply voltage is 28 V [Source: d.pdf, page 7]."
    return LLMResult(text, 1000, 100, model)


def _cell(provider="openai", model="gpt-4o-mini", items=ITEMS, errors=None, contexts=CONTEXTS):
    return matrix.run_cell(provider, model, "system", items, contexts, errors or {})


class TestRunCell:
    def test_scores_quality_abstention_cost_and_latency(self):
        with patch.object(matrix, "call_llm_with_usage", side_effect=_fake_llm):
            cell = _cell()

        assert cell["status"] == "ok"
        assert cell["citation_correctness"] == 1.0
        assert cell["ground_truth_overlap"] == 1.0
        assert cell["abstention"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
        assert cell["usd_per_query"] == pytest.approx((1000 * 0.15 + 100 * 0.60) / 1e6)
        assert cell["latency_p50_s"] <= cell["latency_p95_s"]

    def test_unknown_price_is_na(self):
        with patch.object(matrix, "call_llm_with_usage", side_effect=_fake_llm):
            assert _cell(model="gpt-unlisted")["usd_per_query"] == "n/a"

    def test_missing_token_counts_make_cost_na(self):
        result = LLMResult("answer", None, None, "m")
        with patch.object(matrix, "call_llm_with_usage", return_value=result):
            assert _cell()["usd_per_query"] == "n/a"

    def test_free_openrouter_slug_costs_nothing(self):
        assert matrix.price_for("openrouter", "vendor/model:free") == (0.0, 0.0)
        assert matrix.price_for("openrouter", "vendor/model") is None

    def test_abstention_is_na_without_unanswerable_questions(self):
        with patch.object(matrix, "call_llm_with_usage", side_effect=_fake_llm):
            assert _cell(items=ITEMS[:1])["abstention"] is None

    def test_missing_key_is_a_failed_cell_without_calls(self):
        with patch.object(matrix, "call_llm_with_usage") as llm:
            cell = _cell(provider="anthropic", model="claude-haiku-4-5")

        llm.assert_not_called()
        assert cell["status"] == "failed"
        assert cell["errors"][0]["error"] == "ANTHROPIC_API_KEY is not set"
        assert "ANTHROPIC_API_KEY" in matrix.markdown_table([cell])

    def test_dead_provider_stops_after_consecutive_failures(self):
        items = [{"question": f"q{i}", "ground_truth": "x"} for i in range(5)]
        contexts = {i["question"]: [CHUNK] for i in items}
        with patch.object(
            matrix, "call_llm_with_usage", side_effect=RuntimeError("429 | quota")
        ) as llm:
            cell = _cell(items=items, contexts=contexts)

        assert llm.call_count == matrix.MAX_CONSECUTIVE_ERRORS
        assert cell["status"] == "failed"
        assert len(cell["errors"]) == 5
        # A pipe in the message must not break the table row.
        assert "429 / quota" in matrix.markdown_table([cell])

    def test_empty_completion_and_retrieval_failure_are_errors(self):
        with patch.object(matrix, "call_llm_with_usage", return_value=LLMResult("", 10, 0, "m")):
            cell = _cell(contexts={"q1": [CHUNK]}, errors={"q2": "retrieval failed: boom"})

        assert cell["status"] == "failed"
        assert "no text" in cell["errors"][0]["error"]
        assert cell["errors"][1]["error"] == "retrieval failed: boom"

    def test_account_ids_and_keys_are_not_written_to_results(self):
        error = RuntimeError("bad key sk-or-v1-abc***xyz {'user_id': 'user_123'}")
        with patch.object(matrix, "call_llm_with_usage", side_effect=error):
            message = _cell()["errors"][0]["error"]

        assert "abc" not in message and "user_123" not in message


class TestContexts:
    def test_retrieves_once_then_reads_the_cache(self, tmp_path):
        path = tmp_path / "ctx.json"
        calls = []

        def fake(question, top_k):
            calls.append(question)
            return [CHUNK]

        first, _ = matrix.load_or_build_contexts(ITEMS, 8, path, fake)
        second, _ = matrix.load_or_build_contexts(ITEMS, 8, path, fake)

        assert calls == ["q1", "q2"]
        assert first == second == CONTEXTS

    def test_failures_are_reported_and_not_cached(self, tmp_path):
        path = tmp_path / "ctx.json"

        def fake(question, top_k):
            if question == "q2":
                raise RuntimeError("no quota")
            return [CHUNK]

        contexts, errors = matrix.load_or_build_contexts(ITEMS, 8, path, fake)

        assert list(contexts) == ["q1"]
        assert "no quota" in errors["q2"]
        assert list(json.loads(path.read_text())["contexts"]) == ["q1"]

    def test_rejects_cache_built_with_another_top_k(self, tmp_path):
        path = tmp_path / "ctx.json"
        path.write_text(json.dumps({"top_k": 5, "contexts": {}}))

        with pytest.raises(ValueError, match="top_k=5"):
            matrix.load_or_build_contexts(ITEMS, 8, path)


class TestSelection:
    def test_split_and_limit(self):
        data = [{"split": "dev"}, {}, {"split": "heldout"}]

        assert len(matrix.select_items(data, "dev", None)) == 2
        assert len(matrix.select_items(data, "heldout", None)) == 1
        assert len(matrix.select_items(data, "all", 2)) == 2

    def test_overlap_ignores_citations(self):
        assert matrix.ground_truth_overlap("[Source: voltage.pdf, page 1]", "voltage") == 0.0


def test_main_runs_every_cell_with_one_retrieval_per_question(tmp_path, capsys):
    with (
        patch.object(matrix, "EVALUATION_DATASET", ITEMS),
        patch.object(matrix, "query_collection", return_value=[CHUNK]) as query,
        patch.object(matrix, "rerank", side_effect=lambda q, c, top_k: c),
        patch.object(matrix, "call_llm_with_usage", side_effect=_fake_llm),
    ):
        path = matrix.main(["--output-dir", str(tmp_path)])

    report = json.loads(path.read_text())
    assert query.call_count == 2
    assert report["metadata"]["n_questions"] == 2
    assert report["metadata"]["reproducible"] is False  # openrouter/free is a default
    assert len(report["cells"]) == 6
    assert {c["status"] for c in report["cells"]} == {"ok", "failed"}
    assert "anthropic:claude-haiku-4-5" in capsys.readouterr().out


def test_rejects_unknown_provider():
    with pytest.raises(SystemExit):
        matrix.main(["--models", "mistral:large"])


def test_reports_strict_and_broad_abstention():
    def llm(system, user, max_tokens, model, provider):
        text = "The documentation does not specify it." if "q2" in user else "28 V"
        return LLMResult(text, 1, 1, model)

    with patch.object(matrix, "call_llm_with_usage", side_effect=llm):
        cell = _cell()

    assert cell["abstention"]["recall"] == 0.0
    assert cell["abstention_broad"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert "0.00/0.00/0.00 | 1.00/1.00/1.00" in matrix.markdown_table([cell])


@pytest.mark.parametrize(
    "secret",
    ["{'user_id': 'abc123SECRET'}", '{"user_id": "SECRET"}', "org-SECRET123456", "user_2SECRET99"],
)
def test_redact_removes_account_identifiers(secret):
    assert "SECRET" not in matrix._redact(f"429 {secret}")


@pytest.mark.parametrize(
    "model,reproducible",
    [
        ("openai:gpt-4o-mini", True),
        ("openrouter:openrouter/free", False),
        ("openrouter:openrouter/auto", False),
    ],
)
def test_reproducibility_follows_the_models_of_the_run(tmp_path, model, reproducible):
    # settings.llm_model says nothing about which models a matrix run calls.
    with (
        patch.object(matrix.settings, "llm_model", "openrouter/free"),
        patch.object(matrix, "EVALUATION_DATASET", ITEMS),
        patch.object(matrix, "query_collection", return_value=[CHUNK]),
        patch.object(matrix, "rerank", side_effect=lambda q, c, top_k: c),
        patch.object(matrix, "call_llm_with_usage", side_effect=_fake_llm),
    ):
        path = matrix.main(["--models", model, "--output-dir", str(tmp_path)])

    metadata = json.loads(path.read_text())["metadata"]
    assert metadata["reproducible"] is reproducible
    # The models run, not the .env one, which a matrix run never calls.
    assert metadata["models"] == [model]
    assert metadata["llm_model"] is None and metadata["llm_provider"] is None


@pytest.mark.parametrize("model", ["openai/gpt-4o-mini", "anthropic/claude-haiku-4.5"])
def test_openrouter_paid_models_are_priced(model):
    assert matrix.price_for("openrouter", model) is not None
