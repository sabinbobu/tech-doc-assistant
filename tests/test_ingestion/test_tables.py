"""Table extraction tests. PDFs are drawn on the fly so CI needs no data files."""

from unittest.mock import patch

import pymupdf
import pytest

from techdoc.config import settings
from techdoc.ingestion.pdf_reader import extract_text_from_pdf

_XS = [50, 200, 260, 320, 380]


def _draw_grid(page, rows, y0, xs, height=20):
    """Draw a ruled table; a None cell is left empty."""
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            rect = pymupdf.Rect(xs[c], y0 + r * height, xs[c + 1], y0 + (r + 1) * height)
            page.draw_rect(rect)
            if value:
                page.insert_text((rect.x0 + 3, rect.y1 - 6), value, fontsize=9)


@pytest.fixture
def table_pdf(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), "Table 3 Absolute Maximum Ratings")
    _draw_grid(
        page, [["Parameter", "Min.", "Max.", "Unit"], ["Supply", "-0.3", "28", "V"]], 80, _XS
    )
    # Second fragment of the same table: narrower grid, first column not ruled.
    page.insert_text((53, 154), "Junction temp")
    _draw_grid(page, [["-40", "150", "C"]], 140, _XS[1:])
    path = tmp_path / "t.pdf"
    doc.save(path)
    return path


def test_enabled_by_default():
    assert type(settings).model_fields["table_extraction_enabled"].default is True


def test_disabled_extracts_no_tables(table_pdf, monkeypatch):
    monkeypatch.setattr(settings, "table_extraction_enabled", False)
    assert extract_text_from_pdf(table_pdf).pages[0].tables == []


def test_enabled_extracts_header_rows_and_caption(table_pdf, monkeypatch):
    monkeypatch.setattr(settings, "table_extraction_enabled", True)
    page = extract_text_from_pdf(table_pdf).pages[0]

    (table,) = page.tables
    assert table.header == ["Parameter", "Min.", "Max.", "Unit"]
    assert table.caption == "Table 3 Absolute Maximum Ratings"
    # The fragment is merged and its unruled first column recovered.
    assert table.rows == [["Supply", "-0.3", "28", "V"], ["Junction temp", "-40", "150", "C"]]
    assert "Supply" in page.text


def test_find_tables_failure_degrades_to_plain_text(table_pdf, monkeypatch, caplog):
    monkeypatch.setattr(settings, "table_extraction_enabled", True)
    with patch.object(pymupdf.Page, "find_tables", side_effect=RuntimeError("boom")):
        page = extract_text_from_pdf(table_pdf).pages[0]

    assert page.tables == []
    assert "Supply" in page.text
    assert "Table extraction failed" in caplog.text
