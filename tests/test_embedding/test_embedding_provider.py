"""EMBEDDING_PROVIDER routes embeddings to OpenAI or OpenRouter."""

from unittest.mock import MagicMock, patch

import pytest

from techdoc.config import ConfigError, settings, validate_runtime_config
from techdoc.embedding.vector_store import get_or_create_collection


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "sk-openai")
    monkeypatch.setattr(settings, "openrouter_api_key", "sk-or")
    monkeypatch.setattr(settings, "embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "embedding_provider", "openai")
    monkeypatch.setattr(settings, "llm_provider", "openrouter")


def _embedding_kwargs() -> dict:
    with patch(
        "techdoc.embedding.vector_store.embedding_functions.OpenAIEmbeddingFunction"
    ) as factory:
        get_or_create_collection(MagicMock())
    return factory.call_args.kwargs


def test_openai_is_the_default_path(keys):
    kwargs = _embedding_kwargs()

    assert kwargs["api_key"] == "sk-openai"
    assert kwargs["model_name"] == "text-embedding-3-small"
    assert kwargs["api_base"] is None


def test_openrouter_uses_its_key_base_url_and_model_slug(keys, monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "openrouter")

    kwargs = _embedding_kwargs()

    assert kwargs["api_key"] == "sk-or"
    assert kwargs["model_name"] == "openai/text-embedding-3-small"
    assert kwargs["api_base"] == "https://openrouter.ai/api/v1"


def test_openrouter_only_setup_needs_no_openai_key(keys, monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "openrouter")
    monkeypatch.setattr(settings, "openai_api_key", "")

    validate_runtime_config()


def test_openrouter_embeddings_require_the_openrouter_key(keys, monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "openrouter")
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openrouter_api_key", "")

    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        validate_runtime_config()


def test_unknown_embedding_provider_is_rejected(keys, monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "cohere")

    with pytest.raises(ConfigError, match="EMBEDDING_PROVIDER"):
        validate_runtime_config()
