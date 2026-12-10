"""
What produced a result file: code version, models and dataset.

A score with none of these cannot be compared with a later one.
"""

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from techdoc.config import settings

RESULTS_DIR = Path(__file__).parent / "results"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# These pick a model per call.
ROUTER_MODELS = frozenset({"openrouter/free", "openrouter/auto"})


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=5, cwd=PROJECT_ROOT
        )
    except Exception:
        return None
    # A container without .git exits non-zero with empty output, which is not "clean".
    return done.stdout.strip() if done.returncode == 0 else None


def run_metadata(dataset: list[dict], split: str) -> dict:
    sha = _git("rev-parse", "HEAD")
    # A run's own result files must not mark the code it measured as modified.
    status = _git("status", "--porcelain", "--", ".", ":(exclude)evaluation/results")
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": sha,
        "git_dirty": None if status is None else bool(status),
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "reranking_enabled": settings.reranking_enabled,
        "table_extraction_enabled": settings.table_extraction_enabled,
        "retrieval_top_k": settings.retrieval_top_k,
        "retrieval_candidate_k": settings.retrieval_candidate_k,
        "split": split,
        "n_questions": len(dataset),
        "dataset_sha256": hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest(),
        "reproducible": settings.llm_model not in ROUTER_MODELS,
    }


def write_result(name: str, payload: dict, out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(payload, indent=2))
    return path
