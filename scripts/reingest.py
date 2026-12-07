"""
Rebuild the vector store from scratch, from data/raw/ only.

WHY THIS SCRIPT EXISTS:
embed_chunks() upserts — safe for re-running the same document, but it never
removes anything. Documents ingested through the Streamlit UI (uploads saved
to a tempfile) stay in the collection forever, even after the browser tab is
closed. Over time the collection accumulates chunks from documents that were
only ever meant to be a one-off test upload, alongside your real corpus in
data/raw/. There's no "list what's actually in there and prune the rest" tool
except this one.

This is the fix for that: wipe the ChromaDB collection completely, then
re-ingest only the PDFs that live in data/raw/ — the durable, intentional
corpus. Anything ingested via the UI and not also saved to data/raw/ is gone
after this runs. That's the point.

RUN WITH:
    uv run python scripts/reingest.py --wipe

Requires OPENAI_API_KEY in your .env (embedding calls hit OpenAI).
"""

import argparse
import logging

from techdoc.chunking.chunker import chunk_document, get_chunk_stats
from techdoc.chunking.cleaner import clean_document
from techdoc.config import ConfigError, settings, validate_runtime_config
from techdoc.embedding.vector_store import (
    COLLECTION_NAME,
    embed_chunks,
    get_chroma_client,
    list_indexed_documents,
    save_document_outline,
)
from techdoc.ingestion.pdf_reader import extract_all_pdfs

logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wipe",
        action="store_true",
        help="Actually delete the existing collection before re-ingesting. "
        "Without this flag, the script only reports what it WOULD do.",
    )
    args = parser.parse_args()

    # Check credentials before touching anything. Ingestion embeds through
    # OpenAI, so a missing key fails every document — better to say so now
    # than after wiping a working collection.
    try:
        validate_runtime_config()
    except ConfigError as exc:
        print(f"\n{exc}\n")
        raise SystemExit(1) from exc

    client = get_chroma_client()
    existing = list_indexed_documents()

    if existing:
        print(f"\nCurrent collection ({sum(d['chunk_count'] for d in existing)} chunks):")
        for indexed in existing:
            print(f"  {indexed['filename']}: {indexed['chunk_count']} chunks")
    else:
        print("\nCurrent collection: empty")

    # A fresh clone may not have the directory at all — git can't track an
    # empty one. Report it as a setup step rather than letting extract_all_pdfs
    # raise FileNotFoundError further down.
    if not settings.data_raw_dir.exists():
        logger.error(
            f"{settings.data_raw_dir} does not exist. Create it and add your PDFs:\n"
            f"    mkdir -p {settings.data_raw_dir}"
        )
        raise SystemExit(1)

    pdf_files = sorted(settings.data_raw_dir.glob("*.pdf"))
    print(f"\ndata/raw/ contains {len(pdf_files)} PDF(s):")
    for pdf in pdf_files:
        print(f"  {pdf.name}")

    if not args.wipe:
        print(
            "\nDry run — no changes made. Re-run with --wipe to delete the "
            "existing collection and rebuild it from data/raw/ only."
        )
        return

    # Extract BEFORE deleting anything. This ordering is the whole point:
    # the previous version wiped the collection first and only then discovered
    # there was nothing to rebuild it from, so a user with an empty data/raw/
    # (which is every fresh clone) lost a working index and got a stack trace.
    # A rebuild that can't produce anything must not destroy what's there.
    if not pdf_files:
        logger.error(
            f"No PDFs found in {settings.data_raw_dir} — nothing to ingest. "
            "The existing collection was left untouched. Add PDF files to that "
            "directory and re-run."
        )
        raise SystemExit(1)

    documents = extract_all_pdfs(settings.data_raw_dir)
    if not documents:
        logger.error(
            f"Found {len(pdf_files)} file(s) in {settings.data_raw_dir} but could not "
            "extract text from any of them. The existing collection was left untouched."
        )
        raise SystemExit(1)

    if existing:
        logger.info(f"Deleting collection '{COLLECTION_NAME}'...")
        client.delete_collection(name=COLLECTION_NAME)

    for doc in documents:
        cleaned = clean_document(doc)
        chunks = chunk_document(cleaned)
        stats = get_chunk_stats(chunks)
        logger.info(f"{doc.filename}: {stats}")
        embed_chunks(chunks)
        save_document_outline(cleaned)

    print("\nDone. Final collection:")
    for indexed in list_indexed_documents():
        print(f"  {indexed['filename']}: {indexed['chunk_count']} chunks")


if __name__ == "__main__":
    main()
