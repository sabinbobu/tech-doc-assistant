import asyncio
import json
import threading
from unittest.mock import patch

from techdoc.extraction.specs import SpecExtraction, SpecExtractionError, SpecRow
from techdoc.mcp_server.server import SpecInput, docs_extract_specs


def _call() -> dict:
    params = SpecInput(part="BTS7200-2EPA", section="absolute maximum ratings")
    return json.loads(asyncio.run(docs_extract_specs(params)))


def test_success_returns_the_validated_json():
    row = SpecRow(parameter="Supply", symbol="VS", max="28", unit="V", page=7, citation="d, page 7")
    result = SpecExtraction(
        part="BTS7200-2EPA", section="ratings", source_filename="d", parameters=[row]
    )
    with patch("techdoc.mcp_server.server.extract_specs", return_value=result):
        assert _call()["parameters"][0]["max"] == "28"


def test_extraction_error_is_returned_not_raised():
    error = SpecExtractionError("unknown_part", "No indexed document matches")
    with patch("techdoc.mcp_server.server.extract_specs", side_effect=error):
        assert _call() == {"error": "unknown_part", "message": "No indexed document matches"}


def test_unexpected_exception_is_returned_not_raised():
    with patch("techdoc.mcp_server.server.extract_specs", side_effect=ValueError("x")):
        assert _call()["error"] == "internal_error"


def test_unexpected_exception_text_is_not_returned():
    with patch("techdoc.mcp_server.server.extract_specs", side_effect=ValueError("user_SECRET")):
        assert _call() == {"error": "internal_error", "message": "ValueError"}


def test_extraction_runs_off_the_event_loop_thread():
    seen = []

    def blocking(part, section):
        seen.append(threading.current_thread())
        raise SpecExtractionError("no_content", "none")

    with patch("techdoc.mcp_server.server.extract_specs", side_effect=blocking):
        _call()
    assert seen[0] is not threading.main_thread()
