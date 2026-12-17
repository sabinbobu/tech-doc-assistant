"""
Embedding generation and vector storage using ChromaDB.

WHAT HAPPENS HERE:
1. Take each Chunk's text
2. Send it to an embedding model → get back a vector of ~1536 numbers
3. Store that vector + original text + metadata in ChromaDB

WHY CHROMADB FOR DEVELOPMENT:
ChromaDB runs fully locally — no server, no cloud account, no cost.
It persists to disk (the vectorstore/ directory) so restarts don't re-embed.
All vector-DB logic is isolated in this module, so moving to pgvector or a
hosted store touches one file.
"""

import json
import logging
import re
from pathlib import Path
from typing import Literal

import chromadb
import opik
from chromadb.api.types import Metadata, Where
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from techdoc.chunking.models import Chunk
from techdoc.config import settings
from techdoc.ingestion.models import DocumentContent, OutlineEntry

logger = logging.getLogger(__name__)

# Name of the collection inside ChromaDB
COLLECTION_NAME = "tech_docs"

# Where per-document outlines are persisted — see save_document_outline().


def get_chroma_client() -> chromadb.api.ClientAPI:
    """
    Create or connect to a persistent ChromaDB instance.

    PersistentClient saves data to disk — vectors survive process restarts.
    This means you only embed your documents ONCE, not on every run.
    Like flashing config to EEPROM vs. recalculating every boot.

    NOTE ON THE RETURN TYPE: `chromadb.PersistentClient` is a factory
    *function*, not a class — annotating with it is invalid (mypy:
    'Function "chromadb.PersistentClient" is not valid as a type'), and it
    silently degraded every downstream call on this client to `Any`, which
    hid real type errors in this module. `ClientAPI` is what the factory
    actually declares it returns.
    """
    vectorstore_path = settings.vectorstore_dir
    vectorstore_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(vectorstore_path))
    logger.info(f"ChromaDB connected at: {vectorstore_path}")
    return client


def get_or_create_collection(
    client: chromadb.api.ClientAPI,
) -> chromadb.Collection:
    """
    Get existing collection or create a new one.

    We use OpenAI's embedding function directly in ChromaDB so that
    queries are automatically embedded with the same model as the chunks.
    This guarantees vector space consistency — same model in, same model out.
    """
    api_key, model, api_base = settings.openai_api_key, settings.embedding_model, None
    if settings.embedding_provider.strip().lower() == "openrouter":
        api_key, api_base = settings.openrouter_api_key, "https://openrouter.ai/api/v1"
        # OpenRouter slugs are vendor-prefixed; the model itself is unchanged,
        # so an index built through OpenAI stays valid.
        model = model if "/" in model else f"openai/{model}"

    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=model,
        api_base=api_base,
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        # Suppressed below: Chroma's own bundled OpenAIEmbeddingFunction does
        # not satisfy the EmbeddingFunction[...] generic that its own
        # get_or_create_collection declares. That's an inconsistency inside
        # chromadb 1.5.8's type surface, not something callers can fix; the
        # pairing is the one Chroma's own docs prescribe and works at runtime.
        embedding_function=openai_ef,  # type: ignore[arg-type]
        metadata={"hnsw:space": "cosine"},  # cosine similarity for semantic search
    )

    logger.info(f"Collection '{COLLECTION_NAME}' ready ({collection.count()} vectors stored)")
    return collection


def embed_chunks(chunks: list[Chunk]) -> None:
    """
    Embed all chunks and store them in ChromaDB.

    This is the OFFLINE step — run once per document ingestion.
    Not called during query time.

    ChromaDB expects three parallel lists:
    - ids: unique string identifier per chunk
    - documents: the raw text (stored alongside vector for retrieval)
    - metadatas: dict of metadata per chunk (source, page, etc.)

    ChromaDB handles the actual embedding call internally using
    the embedding_function we attached to the collection.

    Args:
        chunks: List of Chunk objects from the chunking module.
    """
    if not chunks:
        logger.warning("No chunks to embed — skipping")
        return

    client = get_chroma_client()
    collection = get_or_create_collection(client)

    # Build the three parallel lists ChromaDB expects
    ids = [f"chunk_{chunk.chunk_index}_{chunk.source_filename}" for chunk in chunks]
    # Prepend a source/section breadcrumb to the text that actually gets
    # embedded and BM25-indexed — chunk.section already existed as metadata
    # but neither retrieval arm ever saw it, which is why a terse spec-table
    # entry like "Interface type / Hi-Speed USB..." couldn't outrank an
    # unrelated but more prose-like passage (measured: recall@8 = 0.00 on
    # both Epson spec-lookup questions in evaluation/dataset.py). No
    # breadcrumb for chunks with no section (None) — unchanged behavior.
    documents = [
        f"{chunk.source_filename} > {chunk.section} > page {chunk.page_number}\n\n{chunk.text}"
        if chunk.section
        else chunk.text
        for chunk in chunks
    ]
    # Annotated as Chroma's own Metadata alias, not inferred: a plain
    # list[dict[str, str | int | None]] is NOT assignable to
    # list[Metadata] (list is invariant in its element type), so without
    # this the upsert call below fails type checking for a difference
    # that doesn't exist at runtime.
    metadatas: list[Metadata] = [
        {
            "source_filename": chunk.source_filename,
            "source_filepath": chunk.source_filepath,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "citation": chunk.citation,
            # None (no outline, or a page before the first outline entry)
            # is silently dropped by Chroma rather than stored or rejected —
            # downstream .get("section") still correctly returns None.
            "section": chunk.section,
        }
        for chunk in chunks
    ]

    # Batch upsert — "upsert" means insert or update if already exists
    # This makes re-ingestion safe: running twice won't duplicate vectors
    # Like an idempotent CAN message handler
    logger.info(f"Embedding {len(chunks)} chunks...")

    # ChromaDB recommends batching large inserts
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch_ids = ids[i : i + batch_size]
        batch_docs = documents[i : i + batch_size]
        batch_meta = metadatas[i : i + batch_size]

        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
        )
        logger.info(f"  Embedded batch {i // batch_size + 1} ({len(batch_ids)} chunks)")

    # Upsert replaces ids that still exist but never removes ids that don't: a
    # shorter revision of a document would otherwise keep the old revision's
    # trailing chunks, and retrieval would cite pages that are no longer there.
    # Pruning runs after the upserts so a failed embedding call leaves the old
    # revision intact instead of a half-empty document.
    _prune_stale_chunks(collection, ids, {chunk.source_filename for chunk in chunks})

    logger.info(f"Done. Collection now has {collection.count()} total vectors.")


def _prune_stale_chunks(
    collection: chromadb.Collection, current_ids: list[str], filenames: set[str]
) -> None:
    """Delete chunks of these documents whose ids are not in the batch just stored."""
    keep = set(current_ids)
    for filename in filenames:
        stored = collection.get(where={"source_filename": filename}, include=[])["ids"]
        stale = [chunk_id for chunk_id in stored if chunk_id not in keep]
        if stale:
            collection.delete(ids=stale)
            logger.info(f"Removed {len(stale)} stale chunks of {filename}")


def _build_source_filter(source_filenames: list[str] | None) -> Where | None:
    """Build a ChromaDB `where` clause scoping a query to specific documents."""
    if not source_filenames:
        return None
    if len(source_filenames) == 1:
        return {"source_filename": source_filenames[0]}
    # Both the value list and the operator dict are annotated to Chroma's own
    # expected shapes. Left to inference they'd come out as list[str] and
    # dict[str, ...] — too narrow and too wide respectively (list is invariant;
    # the operator key must be the Literal, not plain str), and rejected for a
    # difference that has no runtime effect.
    in_values: list[str | int | float | bool] = list(source_filenames)
    in_clause: dict[Literal["$in", "$nin"], list[str | int | float | bool]] = {"$in": in_values}
    return {"source_filename": in_clause}


def list_indexed_documents() -> list[dict]:
    """
    List every distinct document currently stored in the collection.

    All uploaded PDFs share one ChromaDB collection, so this is the only
    way to see what's actually in there and how many chunks each one
    contributed — used by the UI to show per-document status and to
    populate the "search within" document picker.

    Returns:
        List of dicts sorted by filename: [{"filename": ..., "chunk_count": ...}, ...]
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    if collection.count() == 0:
        return []

    result = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    # `or []` for the type checker (metadatas is Optional in Chroma's return
    # type); str() because a metadata value is typed as a wide union and
    # `counts` is keyed by str — every source_filename we write is already a
    # str, this just proves it to mypy without changing behavior.
    for metadata in result["metadatas"] or []:
        filename = str(metadata.get("source_filename", "Unknown"))
        counts[filename] = counts.get(filename, 0) + 1

    return [
        {"filename": filename, "chunk_count": count} for filename, count in sorted(counts.items())
    ]


def _outline_path(filename: str) -> Path:
    """
    Filesystem path for a document's persisted outline.

    WHY A SIDECAR FILE, NOT A CHROMA RECORD:
    A document's outline (DocumentContent.outline) only exists in memory
    during ingestion — Chunk stores just its own section title, not the
    whole tree. A structural question like "list the TOC" asked long after
    ingestion needs the tree back. Storing it in Chroma as a fake "chunk"
    would pollute hybrid search (a JSON blob would show up as a nonsense
    BM25/vector match); a plain JSON file next to the vector store keeps
    structural metadata cleanly separate from the search index, and reuses
    settings.vectorstore_dir rather than inventing a new configured path.
    """
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
    outlines_dir = settings.vectorstore_dir / "outlines"
    outlines_dir.mkdir(parents=True, exist_ok=True)
    return outlines_dir / f"{safe_name}.json"


def save_document_outline(document: DocumentContent) -> None:
    """
    Persist a document's outline so it survives past the ingestion call.

    A no-op (writes an empty list) for documents with no outline — callers
    don't need to check first. Called once per document, alongside
    embed_chunks(), by every ingestion entry point (scripts/reingest.py,
    src/techdoc/ui/app.py's upload flow).
    """
    path = _outline_path(document.filename)
    payload = [entry.model_dump() for entry in document.outline]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Saved outline for '{document.filename}': {len(payload)} entries")


def load_document_outline(filename: str) -> list[OutlineEntry] | None:
    """
    Load a previously-saved outline for a document.

    Returns None if this document was never ingested with an outline saved
    (predates this feature, or genuinely has no embedded outline) — callers
    should treat that as "no structure available", not an error.
    """
    path = _outline_path(filename)
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [OutlineEntry(**entry) for entry in raw]


def _vector_search(
    collection: chromadb.Collection,
    query_text: str,
    n_results: int,
    where: Where | None,
) -> list[dict]:
    """Cosine-similarity search — finds chunks that are semantically similar."""
    # `where=where` rather than the previous `**({"where": where} if where
    # else {})` splat: Chroma's query() already treats where=None as "no
    # filter", so the splat bought nothing and made the call untypeable
    # (mypy can only see `**dict[str, dict]`, not which keyword it fills).
    results = collection.query(
        query_texts=[query_text],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
        where=where,
    )

    # ChromaDB returns nested lists (one per query) — we only send one query
    # so we unwrap the first element of each list.
    # The three .get()s with `or []` are for the type checker, not runtime:
    # Chroma types these Optional because `include` decides which are
    # populated, and we just asked for all three — so they're never None here.
    documents = results["documents"] or []
    metadatas = results["metadatas"] or []
    distances = results["distances"] or []
    if not documents:
        return []

    retrieved = []
    for text, metadata, distance in zip(
        documents[0],
        metadatas[0],
        distances[0],
        strict=True,
    ):
        retrieved.append(
            {
                "text": text,
                "metadata": metadata,
                "distance": distance,
            }
        )
    return retrieved


# `.lower().split()` alone leaves sentence punctuation glued to the
# adjacent word ("scanner?", "content,"), so a query ending in "?" loses
# its own last word's BM25 signal against a corpus whose commas/periods
# fragment the same words differently. Verified concretely: this dropped
# an exact-match spec chunk from BM25 rank 61 to outside the top 60
# candidates for the query "...L220's scanner?" purely on the dangling
# "?". Keeps internal hyphens/periods/apostrophes ("bts7200-2epa",
# "rule 8.4", "l220's") intact — this corpus's identifiers depend on
# them, so only *leading/trailing* punctuation should be stripped, not
# every non-alphanumeric character.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.'][a-z0-9]+)*")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _keyword_search(
    collection: chromadb.Collection,
    query_text: str,
    n_results: int,
    where: Where | None,
) -> list[dict]:
    """
    BM25 keyword search — finds chunks that share exact terms with the query.

    Vector search alone can miss document-specific keywords (part numbers,
    rule IDs) whose meaning doesn't shift much in embedding space. BM25
    complements it by rewarding exact/near-exact term overlap.

    Rebuilds the BM25 index from the collection's stored text on every call —
    fine at this project's scale (hundreds to low thousands of chunks) since
    there's no persistent index to keep in sync with ingestion.
    """
    corpus = collection.get(
        include=["documents", "metadatas"],
        where=where,
    )
    # `or []` for the type checker — see the same note in _vector_search.
    documents = corpus["documents"] or []
    metadatas = corpus["metadatas"] or []

    if not documents:
        return []

    tokenized_corpus = [_tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query_text))

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_indices = [i for i in ranked_indices if scores[i] > 0][:n_results]

    return [{"text": documents[i], "metadata": metadatas[i], "distance": None} for i in top_indices]


def _reciprocal_rank_fusion(
    vector_results: list[dict],
    keyword_results: list[dict],
    n_results: int,
    k: int = 60,
) -> list[dict]:
    """
    Merge vector and keyword rankings via Reciprocal Rank Fusion (RRF).

    Each chunk's fused score is sum(1 / (k + rank)) across whichever
    list(s) it appears in (rank is 1-indexed). k=60 is the standard RRF
    constant — it flattens the influence of any single rank so a chunk
    doesn't need to be #1 in either list to surface, just consistently
    present. This lets a chunk that's a strong keyword match but a weak
    vector match (or vice versa) still make the final cut.
    """

    def chunk_key(chunk: dict) -> tuple:
        metadata = chunk["metadata"]
        return (metadata.get("source_filename"), metadata.get("chunk_index"))

    scores: dict[tuple, float] = {}
    chunks_by_key: dict[tuple, dict] = {}

    for result_list in (vector_results, keyword_results):
        for rank, chunk in enumerate(result_list, start=1):
            key = chunk_key(chunk)
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
            # Prefer whichever version of the chunk we saw first (the vector
            # list is processed first, so its real `distance` wins over a
            # keyword-only hit's placeholder).
            chunks_by_key.setdefault(key, chunk)

    ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)

    fused = []
    for key in ranked_keys[:n_results]:
        chunk = dict(chunks_by_key[key])
        if chunk["distance"] is None:
            # Keyword-only hit — no cosine distance available. Fall back to
            # a neutral mid-point so the UI's "relevance = 1 - distance"
            # display stays in a sane 0-1 range instead of crashing on None.
            chunk["distance"] = 0.5
        fused.append(chunk)
    return fused


@opik.track(type="tool")
def query_collection(
    query_text: str,
    n_results: int = 5,
    source_filenames: list[str] | None = None,
) -> list[dict]:
    """
    Search the vector store for chunks relevant to the query.

    This is the ONLINE step — called at query time. It runs two searches
    in parallel and fuses the results:
      1. Vector search: ChromaDB embeds query_text with the same model
         used for the chunks, then returns the most semantically similar
         chunks by cosine similarity.
      2. Keyword search: BM25 over the same (optionally filtered) chunks,
         which catches exact-term matches vector search can miss.
    See _reciprocal_rank_fusion for how the two rankings are merged.

    Args:
        query_text: The user's question as a plain string.
        n_results: How many chunks to retrieve (our top-k) after fusion.
        source_filenames: If given, restrict the search to chunks whose
            source_filename metadata is in this list. Every uploaded PDF
            lives in the same collection, so without this a query can
            pull in chunks from an unrelated document. None searches
            everything (the previous, unscoped behavior).

    Returns:
        List of dicts, each containing:
        - text: the chunk text
        - metadata: source, page, citation info
        - distance: similarity score (lower = more similar for cosine;
          keyword-only hits get a neutral placeholder — see
          _reciprocal_rank_fusion)
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    if collection.count() == 0:
        logger.warning("Collection is empty — run embed_chunks first")
        return []

    where = _build_source_filter(source_filenames)

    # Over-fetch candidates from each search before fusing, so a chunk
    # that's merely "good" (not top-1) in one ranking still has a chance
    # to surface if the other ranking likes it too.
    candidate_pool = max(n_results * 3, n_results)
    vector_results = _vector_search(collection, query_text, candidate_pool, where)
    keyword_results = _keyword_search(collection, query_text, candidate_pool, where)

    retrieved = _reciprocal_rank_fusion(vector_results, keyword_results, n_results)

    logger.info(f"Retrieved {len(retrieved)} chunks (hybrid) for query: '{query_text[:60]}...'")
    return retrieved
