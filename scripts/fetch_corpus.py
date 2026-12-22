"""
Download the benchmark corpus into data/raw/, verified by SHA-256.

The PDFs are not redistributed in this repo; each is fetched from its
publisher. The hashes pin the exact revision every README number was measured
on, so a different revision fails loudly instead of silently shifting results.

RUN WITH:
    uv run python scripts/fetch_corpus.py
"""

import argparse
import hashlib
import ssl
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DEST = Path(__file__).resolve().parents[1] / "data" / "raw"


@dataclass(frozen=True)
class CorpusFile:
    filename: str
    url: str
    sha256: str


CORPUS: tuple[CorpusFile, ...] = (
    CorpusFile(
        filename="EpsonPrinterDocumentation.pdf",
        url="https://files.support.epson.com/docid/cpd4/cpd42421.pdf",
        sha256="2c874683a217c15f89433a244c44fc62f57f8b0586d4e64335de497a667a7bd3",
    ),
    CorpusFile(
        filename="MISRA-Compliance-2020.pdf",
        url="https://www.misra.org.uk/app/uploads/2021/06/MISRA-Compliance-2020.pdf",
        sha256="c24ad38f105b18bcc6f883ff893cc8363e9504e9abc1d8e6711cc121ee08410c",
    ),
    CorpusFile(
        filename="infineon-bts7200-2epa-datasheet-en.pdf",
        url="https://www.infineon.com/assets/row/public/documents/10/49/infineon-bts7200-2epa-datasheet-en.pdf",
        # Rev. 2.00, 2026-09-14.
        sha256="1da94e06891dc0d606aca72d8ffd15dbca6292375f454a80746e2c5c63974e60",
    ),
    CorpusFile(
        filename="ti-tcan1042-q1-datasheet.pdf",
        url="https://www.ti.com/lit/ds/symlink/tcan1042-q1.pdf",
        sha256="594092614f8a40eeb6db6eb965c2d02549d55746a491ec6e9ba462d0ef8da463",
    ),
    CorpusFile(
        filename="ti-tps7b69-q1-datasheet.pdf",
        url="https://www.ti.com/lit/ds/symlink/tps7b69-q1.pdf",
        sha256="91652020d6cc8bc6d293c68a11c2b9fe5521bb7f79edd3ee75ff89d6c006c2d2",
    ),
    CorpusFile(
        filename="st-stm32f103c8-datasheet.pdf",
        url="https://www.st.com/resource/en/datasheet/stm32f103c8.pdf",
        sha256="1e54ce18e6c34c5b4a78986f26e245e143748c721009fc9af5953795c30686bc",
    ),
)


class ChecksumError(RuntimeError):
    """A downloaded or existing file does not match its pinned SHA-256."""


def _ssl_context() -> ssl.SSLContext:
    # Python on macOS can fall back to /etc/ssl/cert.pem, which lacks the
    # Sectigo R46 root that infineon.com chains to. certifi's bundle has it;
    # it is present via other dependencies but optional here.
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(item: CorpusFile, dest_dir: Path) -> str:
    """
    Ensure dest_dir/item.filename exists with the pinned hash.

    Returns "present" or "downloaded". Raises ChecksumError when an existing
    file differs (it is never overwritten) or when the download does not
    match (nothing is written).
    """
    target = dest_dir / item.filename
    if target.exists():
        actual = sha256_of(target)
        if actual != item.sha256:
            raise ChecksumError(
                f"{target} exists but its SHA-256 is {actual}, expected {item.sha256}. "
                "Move it aside to download the pinned revision."
            )
        return "present"

    dest_dir.mkdir(parents=True, exist_ok=True)
    # Some publishers reject urllib's default user agent.
    request = urllib.request.Request(item.url, headers={"User-Agent": "Mozilla/5.0"})
    with tempfile.NamedTemporaryFile(dir=dest_dir, suffix=".part", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as response:
                while block := response.read(1 << 20):
                    tmp.write(block)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    actual = sha256_of(tmp_path)
    if actual != item.sha256:
        tmp_path.unlink()
        raise ChecksumError(
            f"{item.url} returned SHA-256 {actual}, expected {item.sha256}. "
            "The publisher may have released a new revision. Pages can move between "
            "revisions, so re-check its gold_pages in evaluation/dataset.py when re-pinning."
        )
    tmp_path.replace(target)
    return "downloaded"


def main() -> int:
    """Fetch every corpus file; exit non-zero if any fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()

    failures = 0
    for item in CORPUS:
        try:
            status = fetch(item, args.dest)
            print(f"{status:>10}  {item.filename}")
        except (ChecksumError, OSError) as exc:
            failures += 1
            print(f"{'FAILED':>10}  {item.filename}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
