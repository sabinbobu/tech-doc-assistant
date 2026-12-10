"""
HTTP service for the Technical Documentation Assistant.

    POST /ask     answer a question, streamed as Server-Sent Events
    POST /search  reranked passages, no LLM call

There is no authentication and /ask spends API credits, so it binds to
localhost unless told otherwise.

RUN:
    python -m techdoc.api.app [--host 127.0.0.1] [--port 8000]

/ask events:
    token  {"text": "..."}                 one per piece of the answer
    done   {"sources": [...], "has_answer": bool, "mode": "..."}
    error  {"type": "...", "message": "..."}  terminal; no done event follows

A failed /search is a 502 whose detail has the same type and message. Types:
rate_limited, provider_error, internal_error. The exception itself is only
logged: provider error text can carry account ids and key fragments.
"""

import argparse
import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from techdoc.config import settings
from techdoc.embedding.vector_store import query_collection
from techdoc.generation.generator import stream_answer
from techdoc.retrieval.rerank import rerank, warm_up

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Loading the cross-encoder takes seconds; don't charge it to the first request.
    if not warm_up():
        logger.warning("Reranker unavailable; using hybrid search order")
    yield


app = FastAPI(title="Tech Doc Assistant", lifespan=lifespan)


# Limits match the MCP server's tool inputs.
class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=10, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=10)


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


def _sse(event: str, data: dict) -> str:
    # json.dumps escapes newlines, so the payload always fits one data: line.
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


_ERROR_MESSAGES = {
    "rate_limited": "The model provider is rate limiting requests. Try again later.",
    "provider_error": "The model provider rejected or failed the request.",
    "internal_error": "The request failed. Details are in the server log.",
}


def _public_error(exc: BaseException) -> dict[str, str]:
    """Reduce an exception to a fixed type and message that are safe to return."""
    kind = "internal_error"
    cause: BaseException | None = exc
    # generate_answer wraps SDK errors, so the status code sits further down.
    while cause is not None:
        status = getattr(cause, "status_code", None)
        if isinstance(status, int):
            kind = "rate_limited" if status == 429 else "provider_error"
            break
        cause = cause.__cause__ or cause.__context__
    return {"type": kind, "message": _ERROR_MESSAGES[kind]}


def _answer_events(request: AskRequest) -> Iterator[str]:
    try:
        for item in stream_answer(request.question, n_results=request.top_k):
            if isinstance(item, str):
                yield _sse("token", {"text": item})
            else:
                yield _sse(
                    "done",
                    {
                        "sources": [source.model_dump() for source in item.sources],
                        "has_answer": item.has_answer,
                        "mode": item.mode,
                    },
                )
    except Exception as exc:
        # The 200 status is already on the wire, so the stream is the only
        # place left to report a failure.
        logger.exception("/ask failed")
        yield _sse("error", _public_error(exc))


@app.post("/ask")
def ask(request: AskRequest) -> StreamingResponse:
    return StreamingResponse(
        _answer_events(request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/search")
def search(request: SearchRequest) -> dict:
    try:
        candidate_k = max(settings.retrieval_candidate_k, request.top_k)
        candidates = query_collection(request.query, n_results=candidate_k)
        results = rerank(request.query, candidates, top_k=request.top_k)
    except Exception as exc:
        logger.exception("/search failed")
        raise HTTPException(status_code=502, detail=_public_error(exc)) from exc

    return {
        "query": request.query,
        "results": [
            {
                "text": r["text"],
                "citation": r["metadata"].get("citation", "Unknown"),
                "page_number": r["metadata"].get("page_number", 0),
                "source_filename": r["metadata"].get("source_filename", "Unknown"),
                "distance": r["distance"],
                "rerank_score": r.get("rerank_score"),
            }
            for r in results
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the Tech Doc Assistant over HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
