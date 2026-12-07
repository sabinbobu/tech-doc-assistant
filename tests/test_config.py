"""
Tests for runtime configuration validation.

WHY THESE EXIST:
Every API key defaults to "" so the package imports cleanly in CI without
secrets. The cost of that convenience used to be that a missing key surfaced
as a raw 401 from inside the embedding call — a ChromaDB stack trace where a
setup instruction belonged.

The case worth pinning hardest is the non-obvious one: OPENAI_API_KEY is
required even when LLM_PROVIDER=anthropic, because embeddings are always
OpenAI regardless of who writes the answer. That rule is easy to "simplify"
away during a later refactor, which is exactly why it gets a test.

Settings is constructed with _env_file=None throughout so a developer's real
.env can never make these pass or fail — the whole point is testing what
happens with specific key combinations.
"""

from unittest.mock import patch

import pytest

from techdoc import config as config_module
from techdoc.config import ConfigError, Settings, validate_runtime_config


def _validate_with(**overrides) -> None:
    """Run validate_runtime_config against a throwaway Settings, ignoring .env."""
    settings = Settings(_env_file=None, **overrides)
    with patch.object(config_module, "settings", settings):
        validate_runtime_config()


class TestOpenAIKeyAlwaysRequired:
    """Embeddings go through OpenAI whatever llm_provider says."""

    def test_missing_openai_key_is_rejected_for_openai_provider(self):
        with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
            _validate_with(openai_api_key="", llm_provider="openai")

    def test_missing_openai_key_is_rejected_even_for_anthropic_provider(self):
        # The non-obvious rule. A user who sets LLM_PROVIDER=anthropic and
        # supplies only an Anthropic key still cannot embed anything.
        with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
            _validate_with(
                openai_api_key="",
                anthropic_api_key="sk-ant-test",
                llm_provider="anthropic",
            )

    def test_error_explains_why_openai_is_needed_regardless_of_provider(self):
        # The message is the feature here — a bare "OPENAI_API_KEY missing"
        # would send an Anthropic user looking for a bug that isn't there.
        with pytest.raises(ConfigError) as exc_info:
            _validate_with(
                openai_api_key="",
                anthropic_api_key="sk-ant-test",
                llm_provider="anthropic",
            )
        assert "embeddings" in str(exc_info.value).lower()

    def test_whitespace_only_key_counts_as_missing(self):
        with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
            _validate_with(openai_api_key="   ", llm_provider="openai")


class TestProviderSpecificKeys:
    def test_anthropic_provider_requires_anthropic_key(self):
        with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
            _validate_with(
                openai_api_key="sk-test",
                anthropic_api_key="",
                llm_provider="anthropic",
            )

    def test_openrouter_provider_requires_openrouter_key(self):
        with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
            _validate_with(
                openai_api_key="sk-test",
                openrouter_api_key="",
                llm_provider="openrouter",
            )

    def test_unknown_provider_is_rejected_by_name(self):
        with pytest.raises(ConfigError, match="not a known provider"):
            _validate_with(openai_api_key="sk-test", llm_provider="bogus")


class TestValidConfigurations:
    def test_openai_provider_with_openai_key_passes(self):
        _validate_with(openai_api_key="sk-test", llm_provider="openai")

    def test_anthropic_provider_with_both_keys_passes(self):
        _validate_with(
            openai_api_key="sk-test",
            anthropic_api_key="sk-ant-test",
            llm_provider="anthropic",
        )

    def test_openrouter_provider_with_both_keys_passes(self):
        _validate_with(
            openai_api_key="sk-test",
            openrouter_api_key="sk-or-test",
            llm_provider="openrouter",
        )

    def test_provider_name_is_case_insensitive(self):
        # LLM_PROVIDER=OpenAI in a .env shouldn't be a configuration error.
        _validate_with(openai_api_key="sk-test", llm_provider="OpenAI")
