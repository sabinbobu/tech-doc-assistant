"""Provider errors can carry account ids; MCP tools must not hand them to the caller."""

import asyncio
from unittest.mock import patch

import pytest

from techdoc.mcp_server.server import (
    AskInput,
    SearchInput,
    docs_ask,
    docs_search,
    docs_status,
)

SECRET = "user_id=acct-123"


@pytest.mark.parametrize(
    ("target", "call"),
    [
        ("query_collection", lambda: docs_search(SearchInput(query="what is a deviation"))),
        ("generate_answer", lambda: docs_ask(AskInput(question="what is a deviation"))),
        ("get_chroma_client", docs_status),
    ],
)
def test_exception_text_is_not_returned(target, call):
    with patch(f"techdoc.mcp_server.server.{target}", side_effect=RuntimeError(SECRET)):
        response = asyncio.run(call())

    assert SECRET not in response
    assert "RuntimeError" in response
