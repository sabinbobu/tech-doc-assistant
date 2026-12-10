"""
Tests for the shared LLM gateway (src/techdoc/generation/llm_client.py).

This is where provider dispatch (openai/anthropic/openrouter) is actually
tested — generator.py, query_rewrite.py, and query_plan.py all delegate here,
so their own tests only need to check that they call this module correctly,
not re-test dispatch themselves.

We mock the SDK client classes directly (openai.OpenAI, anthropic.Anthropic) —
no real network calls, no API keys needed.
"""

from unittest.mock import MagicMock, patch

import pytest

from techdoc.generation import llm_client


def _openai_style_response(text: str) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content=text))]
    return response


def _anthropic_style_response(text: str) -> MagicMock:
    # A real TextBlock, not MagicMock(text=...): _call_anthropic now narrows
    # the content-block union with isinstance() before reading .text, and a
    # bare mock passes no isinstance check. Using the real type also means
    # this fixture stays honest if the SDK's block shape changes.
    from anthropic.types import TextBlock

    response = MagicMock()
    response.content = [TextBlock(type="text", text=text)]
    return response


class TestCallLlmProviderDispatch:
    def test_defaults_to_openai(self):
        with (
            patch.object(llm_client.settings, "llm_provider", "openai"),
            patch.object(llm_client, "_call_openai", return_value="hi") as mock_openai,
            patch.object(llm_client, "_call_anthropic") as mock_anthropic,
            patch.object(llm_client, "_call_openrouter") as mock_openrouter,
        ):
            result = llm_client.call_llm("system", "user", max_tokens=100)

        assert result == "hi"
        mock_openai.assert_called_once_with("system", "user", llm_client.settings.llm_model, 100)
        mock_anthropic.assert_not_called()
        mock_openrouter.assert_not_called()

    def test_uses_anthropic_when_configured(self):
        with (
            patch.object(llm_client.settings, "llm_provider", "anthropic"),
            patch.object(llm_client, "_call_openai") as mock_openai,
            patch.object(llm_client, "_call_anthropic", return_value="hi") as mock_anthropic,
            patch.object(llm_client, "_call_openrouter") as mock_openrouter,
        ):
            result = llm_client.call_llm("system", "user", max_tokens=100)

        assert result == "hi"
        mock_anthropic.assert_called_once()
        mock_openai.assert_not_called()
        mock_openrouter.assert_not_called()

    def test_uses_openrouter_when_configured(self):
        with (
            patch.object(llm_client.settings, "llm_provider", "openrouter"),
            patch.object(llm_client, "_call_openai") as mock_openai,
            patch.object(llm_client, "_call_anthropic") as mock_anthropic,
            patch.object(llm_client, "_call_openrouter", return_value="hi") as mock_openrouter,
        ):
            result = llm_client.call_llm("system", "user", max_tokens=100)

        assert result == "hi"
        mock_openrouter.assert_called_once()
        mock_openai.assert_not_called()
        mock_anthropic.assert_not_called()

    def test_provider_param_overrides_settings(self):
        with (
            patch.object(llm_client.settings, "llm_provider", "openai"),
            patch.object(llm_client, "_call_openrouter", return_value="hi") as mock_openrouter,
        ):
            llm_client.call_llm("system", "user", max_tokens=100, provider="openrouter")

        mock_openrouter.assert_called_once()

    def test_model_param_overrides_settings_llm_model(self):
        with (
            patch.object(llm_client.settings, "llm_provider", "openai"),
            patch.object(llm_client.settings, "llm_model", "gpt-4o-mini"),
            patch.object(llm_client, "_call_openai", return_value="hi") as mock_openai,
        ):
            llm_client.call_llm("system", "user", max_tokens=100, model="gpt-4o")

        mock_openai.assert_called_once_with("system", "user", "gpt-4o", 100)

    def test_no_model_param_falls_back_to_settings_llm_model(self):
        with (
            patch.object(llm_client.settings, "llm_provider", "openai"),
            patch.object(llm_client.settings, "llm_model", "gpt-4o-mini"),
            patch.object(llm_client, "_call_openai", return_value="hi") as mock_openai,
        ):
            llm_client.call_llm("system", "user", max_tokens=100)

        mock_openai.assert_called_once_with("system", "user", "gpt-4o-mini", 100)

    def test_provider_failure_propagates_without_fallback(self):
        """
        Generation is not an optional optimization like reranking/rewriting/
        routing -- a failed call must raise, never silently retry a
        different provider. See this module's docstring.
        """
        with (
            patch.object(llm_client.settings, "llm_provider", "openrouter"),
            patch.object(llm_client, "_call_openrouter", side_effect=RuntimeError("rate limited")),
            patch.object(llm_client, "_call_openai") as mock_openai,
            pytest.raises(RuntimeError, match="rate limited"),
        ):
            llm_client.call_llm("system", "user", max_tokens=100)

        mock_openai.assert_not_called()


class TestCallOpenAI:
    def test_builds_client_and_returns_content(self):
        with patch("openai.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = _openai_style_response("hello")
            mock_openai_cls.return_value = mock_client

            result = llm_client._call_openai("sys", "user", "gpt-4o-mini", 256)

        assert result == "hello"
        _, kwargs = mock_client.chat.completions.create.call_args
        assert kwargs["model"] == "gpt-4o-mini"
        assert kwargs["max_tokens"] == 256
        assert kwargs["temperature"] == 0


class TestCallAnthropic:
    def test_builds_client_and_returns_content(self):
        with patch("anthropic.Anthropic") as mock_anthropic_cls:
            mock_client = MagicMock()
            mock_client.messages.create.return_value = _anthropic_style_response("hello")
            mock_anthropic_cls.return_value = mock_client

            result = llm_client._call_anthropic("sys", "user", "claude-sonnet-5", 256)

        assert result == "hello"
        _, kwargs = mock_client.messages.create.call_args
        assert kwargs["model"] == "claude-sonnet-5"
        assert kwargs["system"] == "sys"

    def test_raises_clearly_on_non_text_block(self):
        """A thinking/tool-use block must fail loudly, not AttributeError."""
        from anthropic.types import ThinkingBlock

        with patch("anthropic.Anthropic") as mock_anthropic_cls:
            mock_client = MagicMock()
            response = MagicMock()
            response.content = [ThinkingBlock(type="thinking", thinking="...", signature="sig")]
            mock_client.messages.create.return_value = response
            mock_anthropic_cls.return_value = mock_client

            with pytest.raises(RuntimeError, match="Expected a text block"):
                llm_client._call_anthropic("sys", "user", "claude-sonnet-5", 256)


class TestCallOpenRouter:
    def test_uses_openrouter_base_url_and_api_key(self):
        with (
            patch.object(llm_client.settings, "openrouter_api_key", "or-key-123"),
            patch("openai.OpenAI") as mock_openai_cls,
        ):
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = _openai_style_response("hello")
            mock_openai_cls.return_value = mock_client

            result = llm_client._call_openrouter(
                "sys", "user", "deepseek/deepseek-chat-v3.1:free", 256
            )

        assert result == "hello"
        mock_openai_cls.assert_called_once_with(
            api_key="or-key-123", base_url="https://openrouter.ai/api/v1"
        )
        _, kwargs = mock_client.chat.completions.create.call_args
        assert kwargs["model"] == "deepseek/deepseek-chat-v3.1:free"
        assert kwargs["max_tokens"] == 256


class TestCallLlmWithUsage:
    def test_openrouter_reports_tokens_and_serving_model(self):
        with patch("openai.OpenAI") as mock_openai_cls:
            response = _openai_style_response("hello")
            response.usage = MagicMock(prompt_tokens=11, completion_tokens=3)
            response.model = "vendor/actual-model"
            mock_openai_cls.return_value.chat.completions.create.return_value = response

            result = llm_client.call_llm_with_usage(
                "sys", "user", 64, model="openrouter/free", provider="openrouter"
            )

        assert result == llm_client.LLMResult("hello", 11, 3, "vendor/actual-model")

    def test_missing_usage_is_none_not_zero(self):
        with patch("openai.OpenAI") as mock_openai_cls:
            response = _openai_style_response("hello")
            response.usage = None
            response.model = "gpt-4o-mini"
            mock_openai_cls.return_value.chat.completions.create.return_value = response

            result = llm_client.call_llm_with_usage("sys", "user", 64, provider="openai")

        assert result.input_tokens is None and result.output_tokens is None

    def test_anthropic_reports_tokens(self):
        with patch("anthropic.Anthropic") as mock_anthropic_cls:
            response = _anthropic_style_response("hello")
            response.usage = MagicMock(input_tokens=7, output_tokens=2)
            response.model = "claude-haiku-4-5"
            mock_anthropic_cls.return_value.messages.create.return_value = response

            result = llm_client.call_llm_with_usage(
                "sys", "user", 64, model="claude-haiku-4-5", provider="anthropic"
            )

        assert result == llm_client.LLMResult("hello", 7, 2, "claude-haiku-4-5")


class TestStreamLlm:
    def test_openai_style_yields_only_content_deltas(self):
        def chunk(content):
            return MagicMock(choices=[MagicMock(delta=MagicMock(content=content))])

        with patch("openai.OpenAI") as mock_openai_cls:
            create = mock_openai_cls.return_value.chat.completions.create
            create.return_value = iter([chunk("a"), MagicMock(choices=[]), chunk(None), chunk("b")])

            pieces = list(llm_client.stream_llm("sys", "user", 64, provider="openrouter"))

        assert pieces == ["a", "b"]
        assert create.call_args.kwargs["stream"] is True
        assert mock_openai_cls.call_args.kwargs["timeout"] == 60.0

    def test_anthropic_yields_text_stream(self):
        with patch("anthropic.Anthropic") as mock_anthropic_cls:
            stream = mock_anthropic_cls.return_value.messages.stream
            stream.return_value.__enter__.return_value.text_stream = iter(["a", "b"])

            pieces = list(llm_client.stream_llm("sys", "user", 64, provider="anthropic"))

        assert pieces == ["a", "b"]
