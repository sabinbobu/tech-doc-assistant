"""
Technical Documentation Assistant — Streamlit web UI.

A RAG chatbot for technical PDFs. Upload documents, ask questions, get cited answers.

LAYOUT: Real st.sidebar (documents, scope, config) + full-width main area (transcript).
st.chat_input is top-level, so Streamlit pins it to the viewport bottom.

SESSION STATE:
- turns: list[ChatTurn] — conversation history (question, answer, timing, scope)
- processing: bool — ingestion in progress (disables upload)
- ingestion_result: dict | None — last successful upload details
"""

import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from techdoc.chunking.chunker import chunk_document
from techdoc.chunking.cleaner import clean_document
from techdoc.config import ConfigError, settings, validate_runtime_config
from techdoc.embedding.vector_store import (
    embed_chunks,
    get_chroma_client,
    get_or_create_collection,
    list_indexed_documents,
    save_document_outline,
)
from techdoc.generation.generator import generate_answer
from techdoc.generation.models import Answer
from techdoc.ingestion.pdf_reader import extract_text_from_pdf
from techdoc.retrieval.rerank import warm_up as warm_up_reranker
from techdoc.ui.budget import try_consume
from techdoc.ui.components import (
    render_empty_state,
    render_sidebar,
    render_turn,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Bounds what one budgeted question can cost; same limit as the HTTP API.
DEMO_MAX_QUESTION_CHARS = 500


@dataclass
class ChatTurn:
    """
    A single turn in the conversation.

    A mutable dataclass, not a NamedTuple — render_turn's thumbs up/down
    buttons mutate `feedback` in place on the instance stored in
    st.session_state.turns.
    """

    question: str
    answer: Answer
    duration_s: float
    scope: list[str] | None
    feedback: int | None = None


def init_session_state() -> None:
    """Initialize session state keys if not present."""
    if "turns" not in st.session_state:
        st.session_state.turns = []
    if "processing" not in st.session_state:
        st.session_state.processing = False
    if "ingestion_result" not in st.session_state:
        st.session_state.ingestion_result = None


@st.cache_resource(show_spinner="Loading reranker model...")
def warm_reranker() -> bool:
    """
    Pay the cross-encoder's one-time load cost at app boot, not inside the
    first question someone asks.

    Measured on this machine: the load is ~12.4s, and it was landing inside
    the first generate_answer() call — a first question that took 16.7s end to
    end, against ~5s for every one after it in the same process. The model was
    never slow; the first user was just paying for everyone else's warm-up.

    cache_resource, NOT cache_data (which get_index_snapshot below uses):
    cache_data pickles a return VALUE, cache_resource caches a process-global
    RESOURCE and is the one that's correct for a loaded model. The bool here is
    incidental — the point is that Streamlit re-runs this whole script top to
    bottom on every interaction, and cache_resource is what stops that from
    re-entering the loader each time.

    show_spinner tells the user what the wait at boot is for. warm_up() never
    raises; False just means reranking will degrade to hybrid search order.
    """
    return warm_up_reranker()


@st.cache_data(ttl=60, show_spinner=False)
def get_index_snapshot() -> dict:
    """
    Get the current index state: document count and per-document chunk counts.

    Cached with 60s TTL and no spinner. Invalidated explicitly after ingestion
    (see run_ingestion_pipeline). The ttl is belt-and-braces since st.cache_data
    is process-global and another browser tab's upload wouldn't otherwise
    invalidate it.
    """
    collection = get_or_create_collection(get_chroma_client())
    chunk_count = collection.count()

    if chunk_count == 0:
        return {"chunk_count": 0, "documents": []}

    docs = list_indexed_documents()
    return {"chunk_count": chunk_count, "documents": docs}


def run_ingestion_pipeline(pdf_bytes: bytes, display_name: str) -> dict:
    """
    Ingest a PDF: extract, clean, chunk, embed, and store.

    Args:
        pdf_bytes: Raw PDF file content.
        display_name: User-facing filename (e.g., "user-upload.pdf").

    Returns:
        {"filename": str, "pages": int, "chunks": int, "avg_chunk_size": float}

    Raises:
        Any exception from the pipeline (will be caught and displayed as st.error).
    """
    # The upload widget is not rendered in demo mode; this holds even if a
    # session from before a config change still submits one.
    if settings.demo_mode:
        raise PermissionError("PDF upload is disabled in this demo.")

    tmp_path = None
    try:
        # Write to a temporary file — the pipeline expects a file path.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        # Run the pipeline.
        doc = extract_text_from_pdf(tmp_path, display_name=display_name)
        cleaned = clean_document(doc)
        chunks = chunk_document(cleaned)

        # Compute stats before embedding.
        total_chunks = len(chunks)
        avg_size = sum(len(c.text) for c in chunks) / total_chunks if total_chunks > 0 else 0

        # Embed and store.
        embed_chunks(chunks)

        # Persist the document's TOC (pymupdf outline) as a JSON sidecar so
        # "structural" mode (see src/techdoc/retrieval/structure.py) can answer
        # table-of-contents questions for this document without a chunk
        # retrieval that would never reconstruct a whole TOC from fragments.
        save_document_outline(cleaned)

        # Invalidate the cache so the sidebar updates.
        get_index_snapshot.clear()

        return {
            "filename": display_name,
            "pages": len(doc.pages),
            "chunks": total_chunks,
            "avg_chunk_size": avg_size,
        }

    finally:
        # Clean up temp file — the comment in the old code was wrong about
        # tempfile.NamedTemporaryFile(delete=False) handling cleanup.
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def main() -> None:
    """Streamlit app entry point."""
    st.set_page_config(
        page_title="Technical Documentation Assistant",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 Technical Documentation Assistant")
    if settings.demo_mode:
        st.caption("Ask questions about the indexed documents. Demo: PDF upload is disabled.")
    else:
        st.caption("Upload technical PDFs and ask questions in plain English.")

    init_session_state()

    # Check credentials before doing any work. Without this the first symptom
    # of a missing key is a raw 401 from inside the embedding call, rendered
    # through st.error at the bottom of ask() — a stack trace where a setup
    # instruction belongs.
    #
    # The `return` after st.stop() is not redundant. st.stop() halts the script
    # by raising, but only under a real Streamlit runtime; imported directly
    # (as a test does) it is a no-op and execution falls through to the
    # reranker load and then to the exact ValueError this block exists to
    # prevent. Returning makes the guard hold in both worlds.
    try:
        validate_runtime_config()
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()
        return

    # Before the first question, not during it — see warm_reranker's docstring.
    warm_reranker()

    snapshot = get_index_snapshot()
    source_filenames = render_sidebar(snapshot)

    st.markdown("## Conversation")

    # Replay history.
    for turn in st.session_state.turns:
        render_turn(turn)

    # Empty state or example questions.
    if not st.session_state.turns:
        example_question = render_empty_state(snapshot)
        if example_question:
            st.session_state.pending_question = example_question
            st.rerun()

    # New question input (top-level, so Streamlit pins it to viewport bottom).
    question = st.chat_input(
        "Ask a question...",
        disabled=(snapshot["chunk_count"] == 0),
        max_chars=DEMO_MAX_QUESTION_CHARS if settings.demo_mode else None,
    )

    # st.chat_input can't be pre-filled programmatically, so an example-question
    # click (render_empty_state above) stashes its text in pending_question
    # instead and we treat it as this run's submitted question here.
    if not question and "pending_question" in st.session_state:
        question = st.session_state.pop("pending_question")

    # max_chars is enforced by the browser only.
    if question and settings.demo_mode and len(question) > DEMO_MAX_QUESTION_CHARS:
        st.warning(f"Questions are limited to {DEMO_MAX_QUESTION_CHARS} characters.")
        question = None

    # Charged before the call: a failed attempt may still have cost money.
    if question and not try_consume(settings.demo_budget_file, settings.demo_daily_question_limit):
        st.warning("The daily question limit for this app has been reached. Try again tomorrow.")
        question = None

    if question:
        # Echo the user's question.
        st.chat_message("user").write(question)

        # Generate answer.
        start = time.time()
        try:
            with st.spinner("Searching documentation..."):
                answer = generate_answer(question, source_filenames=source_filenames)
            duration_s = time.time() - start

            # Append to history and re-run so the new turn renders via render_turn.
            turn = ChatTurn(
                question=question,
                answer=answer,
                duration_s=duration_s,
                scope=source_filenames,
            )
            st.session_state.turns.append(turn)
            st.rerun()

        except Exception as e:
            # Provider errors can carry account ids; visitors must not see them.
            if settings.demo_mode:
                st.error("Failed to generate an answer. Please try again later.")
            else:
                st.error(f"Failed to generate answer: {e}")
            logger.exception("Answer generation failed")


if __name__ == "__main__":
    main()
