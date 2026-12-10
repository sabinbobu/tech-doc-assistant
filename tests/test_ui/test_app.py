"""Demo-mode and budget behaviour of the Streamlit app, with the pipeline mocked."""

import sys
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from techdoc.config import settings
from techdoc.ui import app as ui

SNAPSHOT_DOCS = [{"filename": "m.pdf", "chunk_count": 3}]


def _script():
    from techdoc.ui.app import main

    main()


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "demo_mode", False)
    monkeypatch.setattr(settings, "demo_daily_question_limit", 0)
    monkeypatch.setattr(settings, "demo_budget_file", tmp_path / "budget.db")
    # The app binds pipeline functions at import, so import it again under the
    # patches below; monkeypatch puts the original module back afterwards.
    monkeypatch.delitem(sys.modules, "techdoc.ui.app", raising=False)
    with (
        patch("techdoc.retrieval.rerank.warm_up", return_value=True),
        patch("techdoc.embedding.vector_store.get_chroma_client"),
        patch("techdoc.embedding.vector_store.get_or_create_collection") as collection,
        patch("techdoc.embedding.vector_store.list_indexed_documents", return_value=SNAPSHOT_DOCS),
        patch(
            "techdoc.generation.generator.generate_answer",
            side_effect=RuntimeError("429 user_SECRET"),
        ) as generate,
    ):
        collection.return_value.count.return_value = 3
        yield generate


def _run(question: str | None = None) -> AppTest:
    app = AppTest.from_function(_script, default_timeout=30)
    app.run()
    if question:
        app.chat_input[0].set_value(question).run()
    return app


def _labels(app: AppTest) -> list[str]:
    return [e.label for e in app.sidebar.expander]


def test_upload_is_offered_normally(pipeline):
    assert any("Add a document" in label for label in _labels(_run()))


def test_demo_mode_removes_upload(pipeline, monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", True)
    assert not any("Add a document" in label for label in _labels(_run()))


def test_demo_mode_refuses_ingestion(monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", True)
    with pytest.raises(PermissionError):
        ui.run_ingestion_pipeline(b"%PDF", "x.pdf")


def test_demo_mode_hides_error_details(pipeline, monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", True)
    app = _run("What is a deviation?")
    assert app.error
    assert not any("user_SECRET" in e.value for e in app.error)


def test_exhausted_budget_makes_no_call(pipeline, monkeypatch):
    monkeypatch.setattr(settings, "demo_daily_question_limit", 1)
    _run("What is a deviation?")
    app = _run("What is a permit?")
    assert pipeline.call_count == 1
    assert any("daily question limit" in w.value for w in app.warning)


def test_overlong_question_is_refused_before_spending_budget(pipeline, monkeypatch):
    monkeypatch.setattr(settings, "demo_mode", True)
    monkeypatch.setattr(settings, "demo_daily_question_limit", 1)
    app = _run("x" * 501)
    assert pipeline.call_count == 0
    assert any("500 characters" in w.value for w in app.warning)
    _run("What is a deviation?")
    assert pipeline.call_count == 1
