"""Run metadata and result files. Git is mocked where its answer matters."""

import json
import re
from types import SimpleNamespace

import pytest

from evaluation import run_record

DATASET = [{"question": "a"}, {"question": "b"}]


def test_metadata_records_the_config():
    meta = run_record.run_metadata(DATASET, "dev")

    assert set(meta) == {
        "timestamp",
        "git_sha",
        "git_dirty",
        "llm_provider",
        "llm_model",
        "embedding_provider",
        "embedding_model",
        "reranking_enabled",
        "table_extraction_enabled",
        "retrieval_top_k",
        "retrieval_candidate_k",
        "split",
        "n_questions",
        "dataset_sha256",
        "reproducible",
    }
    assert meta["split"] == "dev" and meta["n_questions"] == 2
    assert meta["timestamp"].endswith("+00:00")


def test_metadata_without_git_is_none(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_record.subprocess, "run", missing)
    meta = run_record.run_metadata(DATASET, "dev")

    assert meta["git_sha"] is None and meta["git_dirty"] is None


def test_metadata_when_git_exits_non_zero_is_none(monkeypatch):
    def not_a_repository(*args, **kwargs):
        return SimpleNamespace(returncode=128, stdout="")

    monkeypatch.setattr(run_record.subprocess, "run", not_a_repository)
    meta = run_record.run_metadata(DATASET, "dev")

    assert meta["git_sha"] is None and meta["git_dirty"] is None


@pytest.mark.parametrize("porcelain,dirty", [("", False), (" M a.py\n", True)])
def test_git_runs_at_the_project_root(monkeypatch, porcelain, dirty):
    seen = []

    def fake(command, **kwargs):
        seen.append(kwargs["cwd"])
        stdout = "abc123\n" if "rev-parse" in command else porcelain
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(run_record.subprocess, "run", fake)
    meta = run_record.run_metadata(DATASET, "dev")

    assert (meta["git_sha"], meta["git_dirty"]) == ("abc123", dirty)
    assert all((path / "pyproject.toml").exists() for path in seen)


@pytest.mark.parametrize(
    "model,reproducible",
    [("openrouter/free", False), ("openrouter/auto", False), ("gpt-4o-mini", True)],
)
def test_openrouter_free_is_not_reproducible(monkeypatch, model, reproducible):
    monkeypatch.setattr(run_record.settings, "llm_model", model)
    assert run_record.run_metadata(DATASET, "dev")["reproducible"] is reproducible


def test_dataset_hash_is_order_sensitive_and_stable():
    def digest(dataset):
        return run_record.run_metadata(dataset, "dev")["dataset_sha256"]

    assert digest(DATASET) == digest(list(DATASET))
    assert digest(DATASET) != digest(DATASET[::-1])


def test_write_result_names_and_roundtrips(tmp_path):
    payload = {"retrieval": {"hybrid": {"mrr": {"mean": 1.0}}}, "answers": None}

    path = run_record.write_result("compare_dev", payload, tmp_path / "new")

    assert re.fullmatch(r"compare_dev_\d{8}_\d{6}\.json", path.name)
    assert json.loads(path.read_text()) == payload


def test_result_files_do_not_make_the_tree_dirty(monkeypatch):
    commands = []

    def fake(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(run_record.subprocess, "run", fake)
    run_record.run_metadata(DATASET, "dev")

    [status] = [c for c in commands if "status" in c]
    assert status == ["git", "status", "--porcelain", "--", ".", ":(exclude)evaluation/results"]
