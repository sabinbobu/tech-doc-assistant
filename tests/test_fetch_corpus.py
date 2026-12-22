"""Tests for scripts/fetch_corpus.py — network is mocked."""

import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.fetch_corpus import CORPUS, ChecksumError, CorpusFile, fetch

PAYLOAD = b"%PDF-1.4 pinned revision"
GOOD = CorpusFile("doc.pdf", "https://example.invalid/doc.pdf", hashlib.sha256(PAYLOAD).hexdigest())


def _serve(body: bytes):
    return patch("urllib.request.urlopen", return_value=io.BytesIO(body))


def test_downloads_and_verifies(tmp_path: Path) -> None:
    with _serve(PAYLOAD):
        assert fetch(GOOD, tmp_path) == "downloaded"
    assert (tmp_path / "doc.pdf").read_bytes() == PAYLOAD
    assert not list(tmp_path.glob("*.part"))


def test_existing_matching_file_is_not_redownloaded(tmp_path: Path) -> None:
    (tmp_path / "doc.pdf").write_bytes(PAYLOAD)
    with patch("urllib.request.urlopen") as urlopen:
        assert fetch(GOOD, tmp_path) == "present"
    urlopen.assert_not_called()


def test_wrong_download_writes_nothing(tmp_path: Path) -> None:
    # A new hash alone would leave the gold pages pointing at the old layout.
    with _serve(b"a different revision"), pytest.raises(ChecksumError, match="gold_pages"):
        fetch(GOOD, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_existing_mismatched_file_is_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "doc.pdf").write_bytes(b"user's own copy")
    with patch("urllib.request.urlopen") as urlopen, pytest.raises(ChecksumError):
        fetch(GOOD, tmp_path)
    urlopen.assert_not_called()
    assert (tmp_path / "doc.pdf").read_bytes() == b"user's own copy"


def test_manifest_is_well_formed() -> None:
    assert len({c.filename for c in CORPUS}) == len(CORPUS)
    for item in CORPUS:
        assert item.url.startswith("https://")
        assert len(item.sha256) == 64 and int(item.sha256, 16) >= 0
