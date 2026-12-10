"""
Table extraction on top of PyMuPDF's find_tables().

Datasheet tables rarely come out of find_tables() in one piece: a row group
separator splits one table into several fragments, some of them missing the
unruled outer columns. Fragments are therefore stitched back onto the column
grid of the preceding table on the same page.
"""

import logging
import re

import pymupdf as fitz

from techdoc.ingestion.models import TableContent

logger = logging.getLogger(__name__)

# find_tables() prints an advertisement to stdout, which is the MCP transport.
if hasattr(fitz, "no_recommend_layout"):
    fitz.no_recommend_layout()

_NUMBER_CELL_RE = re.compile(r"[-+−]?\d+(?:\.\d+)?")
_CAPTION_RE = re.compile(r"^Table[ \t]+\d+[ \t]*\n?[ \t]*[^\n]*", re.MULTILINE)
_EDGE_TOLERANCE = 6.0


def extract_tables(page: fitz.Page) -> list[TableContent]:
    """Return the ruled tables on a page, or [] if extraction fails."""
    try:
        return _extract(page)
    except Exception:
        logger.warning(
            f"Table extraction failed on page {page.number + 1}, keeping plain text only",
            exc_info=True,
        )
        return []


def _extract(page: fitz.Page) -> list[TableContent]:
    tables: list[TableContent] = []
    grid: list[float] = []  # column edges of the table currently being built

    # "lines_strict" ignores filled boxes, which otherwise turn page banners into tables.
    for found in page.find_tables(strategy="lines_strict").tables:
        edges = _column_edges(found)
        rows = [[_cell_text(page, cell) for cell in row.cells] for row in found.rows]
        if not rows or len(edges) < 3:
            continue
        is_data_first = any(_NUMBER_CELL_RE.fullmatch(cell or "") for cell in rows[0])

        if tables and is_data_first and _fits_grid(edges, grid):
            # Re-cut on the full grid so columns without ruling lines are not lost.
            tables[-1].rows.extend(
                [
                    _cell_text(page, (x0, row.bbox[1], x1, row.bbox[3])) or ""
                    for x0, x1 in zip(grid, grid[1:], strict=False)
                ]
                for row in found.rows
            )
            continue

        header, body = ([], rows) if is_data_first else _split_header(rows)
        above = page.get_text("text", clip=(0, 0, page.rect.width, found.bbox[1]))
        captions = _CAPTION_RE.findall(above)
        tables.append(
            TableContent(
                header=header or [""] * len(rows[0]),
                rows=[[cell or "" for cell in row] for row in body],
                caption=" ".join(captions[-1].split()) if captions else None,
            )
        )
        grid = edges

    return [table for table in tables if table.rows]


def _column_edges(table) -> list[float]:
    xs = sorted(x for row in table.rows for cell in row.cells if cell for x in (cell[0], cell[2]))
    edges: list[float] = []
    for x in xs:
        if not edges or x - edges[-1] > _EDGE_TOLERANCE:
            edges.append(x)
    return edges


def _fits_grid(edges: list[float], grid: list[float]) -> bool:
    return all(any(abs(x - g) <= _EDGE_TOLERANCE for g in grid) for x in edges)


def _cell_text(page: fitz.Page, rect) -> str | None:
    """None marks a cell merged into a neighbour."""
    if rect is None:
        return None
    # table.extract() puts subscripts on their own line ("V\nS"); clipped
    # page text keeps symbols such as "VS" and IDs such as "P_4.1.0.1" intact.
    return " ".join(page.get_text("text", clip=rect).split())


def _split_header(rows: list[list[str | None]]) -> tuple[list[str], list[list[str | None]]]:
    """Fold a two-row header ("Values" over "Min./Typ./Max.") into one row."""
    first = rows[0]
    if (
        len(rows) > 1
        and not rows[1][0]
        and not any(_NUMBER_CELL_RE.fullmatch(cell or "") for cell in rows[1])
    ):
        header, group = [], ""
        for top, sub in zip(first, rows[1], strict=False):
            if top is not None:
                group = top
            header.append(f"{group} {sub}" if sub else top or "")
        return header, rows[2:]
    return [cell or "" for cell in first], rows[1:]
