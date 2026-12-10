"""
Text chunking strategies for RAG pipelines.

We implement two strategies here:
  1. RecursiveCharacterTextSplitter — the production default
  2. SimpleCharacterSplitter — a naive baseline for comparison

WHY TWO STRATEGIES?
The naive baseline exists so evaluation can measure whether the recursive
strategy actually performs better, rather than assuming it.

RECURSIVE CHARACTER SPLITTER — HOW IT WORKS:
It tries to split on natural boundaries in order of preference:
  1. Paragraph breaks (\n\n)  ← most natural split point
  2. Single newlines (\n)
  3. Spaces
  4. Individual characters (last resort — should rarely happen)

This preserves semantic coherence much better than "cut every 1000 chars."
A rule description in MISRA won't get cut in the middle of a sentence —
the splitter will prefer to cut at the nearest paragraph break.
"""

import logging
import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from techdoc.chunking.models import Chunk
from techdoc.ingestion.models import DocumentContent, TableContent

logger = logging.getLogger(__name__)

# RoboHelp-exported PDFs (this corpus's Epson manual) print a literal
# "Parent topic: <title>" line at the end of every subsection. A page's raw
# text often bundles two unrelated subsections together (e.g. envelope
# margins followed by scanning specs) — under chunk_size they'd stay one
# chunk, and the answer to a spec-lookup question gets diluted by an
# unrelated section, which is measurably fatal under BM25's term-frequency
# scoring (verified: recall@8 = 0.00 on two Epson spec questions whose
# gold chunk mixed sections). Splitting on this marker first, before the
# character splitter runs per-segment, keeps each subsection its own chunk.
# No-op for documents without this marker (confirmed: MISRA and the
# Infineon datasheet never contain it) — same output as before this change.
_PARENT_TOPIC_RE = re.compile(r"(Parent topic: [^\n]*\n?)")


def _split_on_parent_topic(text: str) -> list[str]:
    """Pre-segment text at 'Parent topic: ...' boundaries (see module docstring above)."""
    if "Parent topic:" not in text:
        return [text]

    parts = _PARENT_TOPIC_RE.split(text)
    segments: list[str] = []
    buffer = ""
    for part in parts:
        buffer += part
        if _PARENT_TOPIC_RE.fullmatch(part):
            segments.append(buffer)
            buffer = ""
    if buffer.strip():
        segments.append(buffer)
    return segments


def _table_to_markdown(table: TableContent, chunk_size: int) -> list[str]:
    """
    Render a table as markdown, splitting on row boundaries only.

    Every part repeats the caption and header: a bare row of numbers is
    unusable once it is retrieved without knowing which column is Min or Max.
    """

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    head = f"{line(table.header)}\n{line(['---'] * len(table.header))}"
    if table.caption:
        head = f"{table.caption}\n\n{head}"

    parts: list[str] = []
    current = head
    for row in map(line, table.rows):
        if current != head and len(current) + 1 + len(row) > chunk_size:
            parts.append(current)
            current = head
        current += f"\n{row}"
    parts.append(current)
    return parts


@dataclass
class ChunkingConfig:
    """
    Configuration for the chunker.

    Separate from the global Settings because we might want to experiment
    with different chunking configs without changing the app-wide config.
    """

    chunk_size: int = 1000  # Target characters per chunk
    chunk_overlap: int = 200  # Overlap between consecutive chunks
    min_chunk_size: int = 100  # Discard chunks smaller than this (noise)


def chunk_document(
    document: DocumentContent,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """
    Split a document into overlapping chunks ready for embedding.

    This is the main entry point for this module.
    Input: a cleaned DocumentContent
    Output: a flat list of Chunk objects

    The pipeline is:
      for each page → split into chunks → attach metadata → collect all chunks

    Args:
        document: Cleaned DocumentContent (run clean_document first!)
        config: Chunking configuration. Uses defaults if not provided.

    Returns:
        List of Chunk objects with full metadata for citations.
    """
    if config is None:
        config = ChunkingConfig()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        # These are the separators tried in order — preference for natural boundaries
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    all_chunks: list[Chunk] = []
    chunk_index = 0  # Global chunk index across the whole document

    for page in document.pages:
        if not page.text.strip():
            continue

        # Split this page's text into raw string chunks. Pre-segmenting on
        # "Parent topic:" boundaries first (see _split_on_parent_topic) keeps
        # unrelated subsections from being bundled into one chunk; the
        # character splitter then still applies chunk_size/overlap within
        # each segment exactly as before.
        raw_chunks = [
            chunk
            for segment in _split_on_parent_topic(page.text)
            for chunk in splitter.split_text(segment)
        ]

        for raw_chunk in raw_chunks:
            # Skip chunks that are too small — they're usually noise
            # (a stray header that survived cleaning, a lone page number, etc.)
            if len(raw_chunk.strip()) < config.min_chunk_size:
                logger.debug(
                    f"Skipping tiny chunk ({len(raw_chunk)} chars) on page {page.page_number}"
                )
                continue

            # Find where this chunk sits within the page text
            # This lets us reconstruct exact position for debugging
            start_char = page.text.find(raw_chunk)
            end_char = start_char + len(raw_chunk) if start_char != -1 else -1

            all_chunks.append(
                Chunk(
                    text=raw_chunk.strip(),
                    source_filename=document.filename,
                    source_filepath=document.filepath,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    start_char=max(start_char, 0),
                    end_char=max(end_char, 0),
                    section=document.section_for_page(page.page_number),
                )
            )
            chunk_index += 1

        # Added alongside the plain text rather than replacing it: table
        # detection can miss rows, and the text is the only complete copy.
        for table in page.tables:
            for markdown in _table_to_markdown(table, config.chunk_size):
                all_chunks.append(
                    Chunk(
                        text=markdown,
                        source_filename=document.filename,
                        source_filepath=document.filepath,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        start_char=0,
                        end_char=0,
                        section=document.section_for_page(page.page_number),
                    )
                )
                chunk_index += 1

    logger.info(
        f"Chunked '{document.filename}' into {len(all_chunks)} chunks "
        f"(avg {sum(c.char_count for c in all_chunks) // max(len(all_chunks), 1)} chars each)"
    )

    return all_chunks


def get_chunk_stats(chunks: list[Chunk]) -> dict:
    """
    Compute statistics about a set of chunks.

    Log this whenever the chunking config changes, before re-embedding.

    Returns a dict with min/max/avg chunk sizes and total chunk count.
    """
    if not chunks:
        return {"total": 0}

    sizes = [c.char_count for c in chunks]
    return {
        "total_chunks": len(chunks),
        "min_chars": min(sizes),
        "max_chars": max(sizes),
        "avg_chars": sum(sizes) // len(sizes),
        "total_chars": sum(sizes),
    }
