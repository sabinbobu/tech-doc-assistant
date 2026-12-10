"""HTTP service tests. The pipeline's network edges are mocked."""

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from techdoc.api import app as api
from techdoc.retrieval.query_plan import QueryPlan

CHUNK = {
    "text": "A deviation is documented and approved.",
    "metadata": {
        "citation": "m.pdf, page 14",
        "page_number": 14,
        "source_filename": "m.pdf",
    },
    "distance": 0.1,
}
QUESTION = "What is a deviation?"


@pytest.fixture
def client() -> TestClient:
    # Not used as a context manager, so lifespan (model load) never runs.
    return TestClient(api.app)


@pytest.fixture(autouse=True)
def pipeline():
    with (
        patch(
            "techdoc.generation.generator.plan_query",
            return_value=QueryPlan(mode="lookup"),
        ) as plan,
        patch("techdoc.generation.generator.rewrite_query", side_effect=lambda q: (q, [])),
        patch("techdoc.generation.generator.query_collection", return_value=[CHUNK]),
        patch("techdoc.generation.generator.rerank", side_effect=lambda q, c, top_k: c[:top_k]),
    ):
        yield plan


def _events(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


class TestAsk:
    def test_streams_tokens_then_done(self, client):
        with patch(
            "techdoc.generation.generator.stream_llm",
            return_value=iter(["Approved\n", "[Source: m.pdf, page 14]"]),
        ):
            response = client.post("/ask", json={"question": QUESTION})

        assert response.headers["content-type"].startswith("text/event-stream")
        events = _events(response.text)
        assert [name for name, _ in events] == ["token", "token", "done"]
        assert events[0][1] == {"text": "Approved\n"}
        done = events[-1][1]
        assert done["has_answer"] is True
        assert done["sources"][0]["citation"] == "m.pdf, page 14"

    def test_refusal_reports_has_answer_false(self, client):
        refusal = "The provided documentation does not contain information about this topic."
        with patch("techdoc.generation.generator.stream_llm", return_value=iter([refusal])):
            events = _events(client.post("/ask", json={"question": QUESTION}).text)

        assert events[-1][1]["has_answer"] is False

    def test_failure_mid_stream_ends_with_error_event(self, client):
        def failing(*args, **kwargs):
            yield "partial"
            raise ConnectionError("upstream dropped")

        with patch("techdoc.generation.generator.stream_llm", side_effect=failing):
            events = _events(client.post("/ask", json={"question": QUESTION}).text)

        assert [name for name, _ in events] == ["token", "error"]
        assert events[-1][1]["type"] == "internal_error"
        assert "upstream dropped" not in events[-1][1]["message"]

    def test_retrieval_failure_is_an_error_event(self, client):
        with patch(
            "techdoc.generation.generator.query_collection",
            side_effect=RuntimeError("insufficient_quota"),
        ):
            events = _events(client.post("/ask", json={"question": QUESTION}).text)

        assert [name for name, _ in events] == ["error"]
        assert "insufficient_quota" not in events[0][1]["message"]

    def test_empty_completion_is_an_error(self, client):
        with patch("techdoc.generation.generator.stream_llm", return_value=iter([])):
            events = _events(client.post("/ask", json={"question": QUESTION}).text)

        assert [name for name, _ in events] == ["error"]

    def test_structural_answer_is_one_chunk(self, client, pipeline):
        pipeline.return_value = QueryPlan(mode="structural")
        with (
            patch("techdoc.generation.generator.list_indexed_documents", return_value=[]),
            patch(
                "techdoc.generation.generator.render_toc_for_all_documents",
                return_value="1 Intro\n2 Scope",
            ),
            patch("techdoc.generation.generator.stream_llm") as llm,
        ):
            events = _events(client.post("/ask", json={"question": QUESTION}).text)

        llm.assert_not_called()
        assert [name for name, _ in events] == ["token", "done"]
        assert events[0][1] == {"text": "1 Intro\n2 Scope"}
        assert events[1][1]["mode"] == "structural"

    @pytest.mark.parametrize(
        "body",
        [
            {"question": "short"},
            {"question": "x" * 501},
            {"question": "          "},
            {"question": QUESTION, "top_k": 0},
            {"question": QUESTION, "top_k": 11},
            {"question": QUESTION, "unknown": 1},
        ],
    )
    def test_rejects_invalid_input(self, client, body):
        assert client.post("/ask", json=body).status_code == 422


class TestSearch:
    def test_returns_reranked_passages(self, client):
        with (
            patch.object(api, "query_collection", return_value=[CHUNK]) as query,
            patch.object(api, "rerank", return_value=[CHUNK | {"rerank_score": 2.5}]) as rr,
        ):
            response = client.post("/search", json={"query": "deviation", "top_k": 3})

        assert response.status_code == 200
        assert response.json()["results"][0]["rerank_score"] == 2.5
        assert query.call_args.kwargs["n_results"] == 20
        assert rr.call_args.kwargs["top_k"] == 3

    def test_backend_failure_is_502(self, client):
        with patch.object(api, "query_collection", side_effect=RuntimeError("no quota")):
            response = client.post("/search", json={"query": "deviation"})

        assert response.status_code == 502
        assert response.json()["detail"]["type"] == "internal_error"
        assert "no quota" not in response.text

    def test_rejects_invalid_input(self, client):
        assert client.post("/search", json={"query": "ab"}).status_code == 422
        assert client.post("/search", json={"query": "abc", "top_k": 50}).status_code == 422


class _ProviderError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"Error code: {status_code} - {{'user_id': 'user_SECRET'}}")
        self.status_code = status_code


class TestProviderErrorsAreNotLeaked:
    @pytest.mark.parametrize(("status", "kind"), [(429, "rate_limited"), (401, "provider_error")])
    def test_ask(self, client, caplog, status, kind):
        with patch("techdoc.generation.generator.stream_llm", side_effect=_ProviderError(status)):
            response = client.post("/ask", json={"question": QUESTION})

        assert _events(response.text)[-1][1]["type"] == kind
        assert "user_SECRET" not in response.text
        assert "user_SECRET" in caplog.text

    @pytest.mark.parametrize(("status", "kind"), [(429, "rate_limited"), (500, "provider_error")])
    def test_search(self, client, caplog, status, kind):
        with patch.object(api, "query_collection", side_effect=_ProviderError(status)):
            response = client.post("/search", json={"query": "deviation"})

        assert response.json()["detail"]["type"] == kind
        assert "user_SECRET" not in response.text
        assert "user_SECRET" in caplog.text


def test_binds_to_localhost_by_default():
    with patch.object(api.uvicorn, "run") as run:
        api.main([])

    assert run.call_args.kwargs["host"] == "127.0.0.1"
