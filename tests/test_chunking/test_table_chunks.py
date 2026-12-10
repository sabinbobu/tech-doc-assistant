from techdoc.chunking.chunker import ChunkingConfig, chunk_document
from techdoc.chunking.cleaner import clean_document
from techdoc.ingestion.models import DocumentContent, PageContent, TableContent


def _document(rows: int) -> DocumentContent:
    table = TableContent(
        header=["Parameter", "Max."],
        rows=[[f"Voltage {i}", str(i)] for i in range(rows)],
        caption="Table 3 Ratings",
    )
    pages = [
        PageContent(page_number=n, text=f"Common footer\nBody {n} " + "word " * 40, tables=t)
        for n, t in ((1, [table]), (2, []), (3, []))
    ]
    return DocumentContent(filename="d.pdf", filepath="/d.pdf", total_pages=3, pages=pages)


def test_table_becomes_a_markdown_chunk_alongside_the_text():
    chunks = chunk_document(_document(rows=1))
    table_chunks = [c for c in chunks if "| --- |" in c.text]

    (chunk,) = table_chunks
    assert chunk.text == "Table 3 Ratings\n\n| Parameter | Max. |\n| --- | --- |\n| Voltage 0 | 0 |"
    assert chunk.page_number == 1
    assert any("Body 1" in c.text for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_split_table_repeats_header_and_keeps_every_row():
    chunks = chunk_document(_document(rows=30), ChunkingConfig(chunk_size=200, chunk_overlap=0))
    parts = [c.text for c in chunks if "| --- |" in c.text]

    assert len(parts) > 1
    assert all("| Parameter | Max. |\n| --- | --- |" in p for p in parts)
    assert all(len(p) <= 200 for p in parts)
    assert sum(p.count("| Voltage ") for p in parts) == 30


def test_cleaning_headers_and_footers_keeps_tables():
    cleaned = clean_document(_document(rows=2))

    assert "Common footer" not in cleaned.pages[0].text
    assert len(cleaned.pages[0].tables) == 1
