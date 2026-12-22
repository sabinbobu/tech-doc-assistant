"""
Tests for the embedding module.

The ChromaDB collection is replaced with a mock, so no embedding API is
called: the tests are free, fast and deterministic.
"""

from unittest.mock import MagicMock, patch

import chromadb
import pytest
from chromadb.api.types import EmbeddingFunction

from techdoc.chunking.models import Chunk
from techdoc.embedding.vector_store import (
    embed_chunks,
    get_or_create_collection,
    list_indexed_documents,
    load_document_outline,
    query_collection,
    save_document_outline,
)
from techdoc.ingestion.models import DocumentContent, OutlineEntry

# ── Fixtures ──


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """A small set of realistic chunks for testing."""
    return [
        Chunk(
            text="Rule 8.4: A compatible declaration shall be visible when an object is defined.",
            source_filename="misra.pdf",
            source_filepath="/tmp/misra.pdf",
            page_number=23,
            chunk_index=0,
            start_char=0,
            end_char=80,
        ),
        Chunk(
            text=(
                "Rule 8.5: An external object or function shall be declared "
                "in one and only one file."
            ),
            source_filename="misra.pdf",
            source_filepath="/tmp/misra.pdf",
            page_number=24,
            chunk_index=1,
            start_char=0,
            end_char=84,
        ),
    ]


# ── Tests for embed_chunks ──


class TestEmbedChunks:
    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_upserts_correct_number_of_chunks(self, mock_client, mock_collection_fn, sample_chunks):
        """embed_chunks should upsert all provided chunks."""
        mock_collection = MagicMock()
        mock_collection_fn.return_value = mock_collection

        embed_chunks(sample_chunks)

        # upsert should have been called once (both chunks fit in one batch)
        assert mock_collection.upsert.called

        # Check the ids passed to upsert
        call_args = mock_collection.upsert.call_args
        ids = call_args.kwargs["ids"]
        assert len(ids) == 2

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_empty_chunks_skips_upsert(self, mock_client, mock_collection_fn):
        """embed_chunks should not call upsert when given empty list."""
        mock_collection = MagicMock()
        mock_collection_fn.return_value = mock_collection

        embed_chunks([])

        mock_collection.upsert.assert_not_called()

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_metadata_contains_citation(self, mock_client, mock_collection_fn, sample_chunks):
        """Each chunk's metadata should include a citation field."""
        mock_collection = MagicMock()
        mock_collection_fn.return_value = mock_collection

        embed_chunks(sample_chunks)

        call_args = mock_collection.upsert.call_args
        metadatas = call_args.kwargs["metadatas"]

        for meta in metadatas:
            assert "citation" in meta
            assert "misra.pdf" in meta["citation"]
            assert "page" in meta["citation"]


class _OfflineEmbedder(EmbeddingFunction):
    def __init__(self, **_):
        pass

    def __call__(self, input):
        return [[float(len(text)), 1.0] for text in input]

    @staticmethod
    def name() -> str:
        return "offline"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "_OfflineEmbedder":
        return _OfflineEmbedder()


class TestEmbedChunksPrunesStale:
    @staticmethod
    def _chunks(filename: str, count: int) -> list[Chunk]:
        return [
            Chunk(
                text=f"text {i}",
                source_filename=filename,
                source_filepath=f"/tmp/{filename}",
                page_number=i + 1,
                chunk_index=i,
                start_char=0,
                end_char=6,
            )
            for i in range(count)
        ]

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_shorter_revision_deletes_only_the_trailing_chunks(self, mock_client, collection_fn):
        collection = MagicMock()
        collection.get.return_value = {"ids": [f"chunk_{i}_misra.pdf" for i in range(5)]}
        collection_fn.return_value = collection

        embed_chunks(self._chunks("misra.pdf", 3))

        collection.get.assert_called_once_with(where={"source_filename": "misra.pdf"}, include=[])
        deleted = collection.delete.call_args.kwargs["ids"]
        assert sorted(deleted) == ["chunk_3_misra.pdf", "chunk_4_misra.pdf"]

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_same_size_revision_deletes_nothing(self, mock_client, collection_fn):
        collection = MagicMock()
        collection.get.return_value = {"ids": [f"chunk_{i}_misra.pdf" for i in range(3)]}
        collection_fn.return_value = collection

        embed_chunks(self._chunks("misra.pdf", 3))

        collection.delete.assert_not_called()

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_only_the_reingested_documents_are_queried_for_stale_ids(
        self, mock_client, collection_fn
    ):
        collection = MagicMock()
        collection.get.return_value = {"ids": []}
        collection_fn.return_value = collection

        embed_chunks(self._chunks("a.pdf", 1) + self._chunks("b.pdf", 1))

        queried = {
            call.kwargs["where"]["source_filename"] for call in collection.get.call_args_list
        }
        assert queried == {"a.pdf", "b.pdf"}

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_failed_upsert_leaves_the_old_revision_untouched(self, mock_client, collection_fn):
        collection = MagicMock()
        collection.upsert.side_effect = RuntimeError("embedding provider down")
        collection_fn.return_value = collection

        with pytest.raises(RuntimeError):
            embed_chunks(self._chunks("misra.pdf", 3))

        collection.get.assert_not_called()
        collection.delete.assert_not_called()

    def test_shorter_revision_against_a_real_collection(self, tmp_path):
        # The mocks above accept any get/delete arguments; ChromaDB does not.
        client = chromadb.PersistentClient(path=str(tmp_path))
        module = "techdoc.embedding.vector_store"
        with (
            patch(f"{module}.get_chroma_client", return_value=client),
            patch(f"{module}.embedding_functions.OpenAIEmbeddingFunction", _OfflineEmbedder),
        ):
            embed_chunks(self._chunks("misra.pdf", 5))
            embed_chunks(self._chunks("epson.pdf", 2))
            embed_chunks(self._chunks("misra.pdf", 3))
            stored = get_or_create_collection(client).get()["ids"]

        assert sorted(stored) == [
            "chunk_0_epson.pdf",
            "chunk_0_misra.pdf",
            "chunk_1_epson.pdf",
            "chunk_1_misra.pdf",
            "chunk_2_misra.pdf",
        ]


# ── Tests for _vector_search (cosine similarity via ChromaDB) ──


class TestVectorSearch:
    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_no_source_filenames_omits_where_clause(self, mock_client, mock_collection_fn):
        """Without source_filenames, the query should search the whole collection."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {
            "documents": [["text"]],
            "metadatas": [[{"citation": "a.pdf, page 1"}]],
            "distances": [[0.1]],
        }
        mock_collection.get.return_value = {"documents": [], "metadatas": []}
        mock_collection_fn.return_value = mock_collection

        query_collection("a question")

        # `where=None` rather than an absent kwarg: Chroma's query() defaults
        # `where` to None, so passing it explicitly is the same call. The
        # assertion tests the intent (no filter applied), not the call syntax.
        assert mock_collection.query.call_args.kwargs["where"] is None

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_single_source_filename_scopes_query(self, mock_client, mock_collection_fn):
        """A single source_filename should be passed as a plain equality filter."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {
            "documents": [["text"]],
            "metadatas": [[{"citation": "bts7200.pdf, page 1"}]],
            "distances": [[0.1]],
        }
        mock_collection.get.return_value = {"documents": [], "metadatas": []}
        mock_collection_fn.return_value = mock_collection

        query_collection("a question", source_filenames=["bts7200.pdf"])

        assert mock_collection.query.call_args.kwargs["where"] == {"source_filename": "bts7200.pdf"}

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_multiple_source_filenames_use_in_filter(self, mock_client, mock_collection_fn):
        """Multiple source_filenames should be combined with a $in filter."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {
            "documents": [["text"]],
            "metadatas": [[{"citation": "a.pdf, page 1"}]],
            "distances": [[0.1]],
        }
        mock_collection.get.return_value = {"documents": [], "metadatas": []}
        mock_collection_fn.return_value = mock_collection

        query_collection("a question", source_filenames=["a.pdf", "b.pdf"])

        assert mock_collection.query.call_args.kwargs["where"] == {
            "source_filename": {"$in": ["a.pdf", "b.pdf"]}
        }


# ── Tests for _keyword_search (BM25) ──


class TestKeywordSearch:
    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_ranks_exact_term_match_first(self, mock_client, mock_collection_fn):
        """A chunk containing the query's exact keyword should outrank one that doesn't."""
        # Three documents, not two — with only two docs, a term that appears
        # in exactly one of them has a classic-BM25 idf of exactly zero
        # (log((N-freq+0.5)/(freq+0.5)) == log(1) when N=2, freq=1), which
        # would make this test pass or fail by degenerate accident rather
        # than by testing real ranking behavior.
        mock_collection = MagicMock()
        mock_collection.count.return_value = 3
        mock_collection.get.return_value = {
            "documents": [
                "The BTS7200-2EPA is a two-channel high-side switch for automotive use.",
                "General guidance on writing safe embedded C code.",
                "MISRA Rule 8.4 requires a compatible declaration to be visible.",
            ],
            "metadatas": [
                {"source_filename": "bts7200.pdf", "chunk_index": 0},
                {"source_filename": "misra.pdf", "chunk_index": 0},
                {"source_filename": "misra.pdf", "chunk_index": 1},
            ],
        }
        # No vector-search hits — isolates this test to BM25 ranking behavior.
        mock_collection.query.return_value = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        mock_collection_fn.return_value = mock_collection

        results = query_collection("BTS7200-2EPA high-side switch", n_results=1)

        assert results[0]["metadata"]["source_filename"] == "bts7200.pdf"

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_empty_corpus_returns_empty_list(self, mock_client, mock_collection_fn):
        """An empty (post-filter) corpus shouldn't crash BM25 indexing."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 1
        mock_collection.get.return_value = {"documents": [], "metadatas": []}
        mock_collection.query.return_value = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        mock_collection_fn.return_value = mock_collection

        results = query_collection("anything")

        assert results == []


# ── Tests for _reciprocal_rank_fusion ──


class TestReciprocalRankFusion:
    def test_chunk_present_in_both_lists_outranks_single_list_hits(self):
        from techdoc.embedding.vector_store import _reciprocal_rank_fusion

        shared = {
            "text": "shared chunk",
            "metadata": {"source_filename": "a.pdf", "chunk_index": 0},
            "distance": 0.2,
        }
        vector_only = {
            "text": "vector-only chunk",
            "metadata": {"source_filename": "a.pdf", "chunk_index": 1},
            "distance": 0.1,
        }
        keyword_only = {
            "text": "keyword-only chunk",
            "metadata": {"source_filename": "a.pdf", "chunk_index": 2},
            "distance": None,
        }

        fused = _reciprocal_rank_fusion(
            vector_results=[vector_only, shared],
            keyword_results=[shared, keyword_only],
            n_results=3,
        )

        assert fused[0]["text"] == "shared chunk"

    def test_keyword_only_hit_gets_neutral_distance_placeholder(self):
        from techdoc.embedding.vector_store import _reciprocal_rank_fusion

        keyword_only = {
            "text": "keyword-only chunk",
            "metadata": {"source_filename": "a.pdf", "chunk_index": 2},
            "distance": None,
        }

        fused = _reciprocal_rank_fusion(
            vector_results=[], keyword_results=[keyword_only], n_results=1
        )

        assert fused[0]["distance"] == 0.5

    def test_respects_n_results_limit(self):
        from techdoc.embedding.vector_store import _reciprocal_rank_fusion

        chunks = [
            {
                "text": f"chunk {i}",
                "metadata": {"source_filename": "a.pdf", "chunk_index": i},
                "distance": 0.1 * i,
            }
            for i in range(5)
        ]

        fused = _reciprocal_rank_fusion(vector_results=chunks, keyword_results=[], n_results=2)

        assert len(fused) == 2


# ── Tests for query_collection (composition) ──


class TestQueryCollection:
    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_returns_results_with_expected_keys(self, mock_client, mock_collection_fn):
        """Query results should always have text, metadata, and distance keys."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 2
        mock_collection.query.return_value = {
            "documents": [["Some relevant chunk text"]],
            "metadatas": [[{"citation": "misra.pdf, page 23", "page_number": 23}]],
            "distances": [[0.12]],
        }
        mock_collection.get.return_value = {"documents": [], "metadatas": []}
        mock_collection_fn.return_value = mock_collection

        results = query_collection("What is Rule 8.4?", n_results=1)

        assert len(results) == 1
        assert "text" in results[0]
        assert "metadata" in results[0]
        assert "distance" in results[0]

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_empty_collection_returns_empty_list(self, mock_client, mock_collection_fn):
        """Querying an empty collection should return empty list, not crash."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_collection_fn.return_value = mock_collection

        results = query_collection("any question")

        assert results == []
        mock_collection.query.assert_not_called()


# ── Tests for list_indexed_documents ──


class TestListIndexedDocuments:
    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_empty_collection_returns_empty_list(self, mock_client, mock_collection_fn):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_collection_fn.return_value = mock_collection

        assert list_indexed_documents() == []

    @patch("techdoc.embedding.vector_store.get_or_create_collection")
    @patch("techdoc.embedding.vector_store.get_chroma_client")
    def test_groups_and_counts_by_source_filename(self, mock_client, mock_collection_fn):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 3
        mock_collection.get.return_value = {
            "metadatas": [
                {"source_filename": "misra.pdf"},
                {"source_filename": "misra.pdf"},
                {"source_filename": "bts7200.pdf"},
            ]
        }
        mock_collection_fn.return_value = mock_collection

        result = list_indexed_documents()

        assert result == [
            {"filename": "bts7200.pdf", "chunk_count": 1},
            {"filename": "misra.pdf", "chunk_count": 2},
        ]


# ── Tests for document outline persistence ──


class TestDocumentOutlinePersistence:
    @pytest.fixture(autouse=True)
    def outlines_in_tmp_dir(self, tmp_path):
        """Route outline storage to a throwaway directory instead of the
        real vectorstore/outlines/ — these tests write real files."""
        with patch("techdoc.embedding.vector_store.settings.vectorstore_dir", tmp_path):
            yield tmp_path

    def _document(self, filename: str, outline: list[OutlineEntry]) -> DocumentContent:
        return DocumentContent(
            filename=filename,
            filepath=f"/tmp/{filename}",
            total_pages=10,
            pages=[],
            outline=outline,
        )

    def test_round_trips_an_outline(self):
        outline = [
            OutlineEntry(level=1, title="1 Overview", page=1),
            OutlineEntry(level=2, title="1.1 Details", page=2),
        ]
        save_document_outline(self._document("ds.pdf", outline))

        loaded = load_document_outline("ds.pdf")

        assert loaded == outline

    def test_missing_document_returns_none_not_error(self):
        assert load_document_outline("never-ingested.pdf") is None

    def test_document_with_empty_outline_saves_and_loads_as_empty_list(self):
        """A document with no embedded outline must not be indistinguishable
        from a document that was never ingested at all -- render_toc's
        caller needs both to resolve to 'no structure' safely, but the
        distinction still matters for correctness: this asserts the empty
        case round-trips as [], not None."""
        save_document_outline(self._document("scanned.pdf", []))

        assert load_document_outline("scanned.pdf") == []

    def test_filename_with_unsafe_characters_does_not_crash(self):
        """Real vendor filenames can contain spaces, parens, etc. — the
        sidecar path must sanitize rather than fail."""
        outline = [OutlineEntry(level=1, title="1 Overview", page=1)]
        tricky_name = "infineon bts7200 (rev 1.1).pdf"

        save_document_outline(self._document(tricky_name, outline))

        assert load_document_outline(tricky_name) == outline

    def test_resaving_overwrites_rather_than_appends(self):
        first = [OutlineEntry(level=1, title="Old", page=1)]
        second = [OutlineEntry(level=1, title="New", page=1)]

        save_document_outline(self._document("ds.pdf", first))
        save_document_outline(self._document("ds.pdf", second))

        assert load_document_outline("ds.pdf") == second
