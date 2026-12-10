"""
Shared LLM-calling gateway — one place that knows how to reach OpenAI, Anthropic,
or OpenRouter, used by every module that needs a raw completion call: answer
generation (generator.py), query rewriting (query_rewrite.py), and query
classification (query_plan.py). Before this module existed, all three had their
own copy of the same "if anthropic call X else call Y" dispatch — a third
provider meant writing it a third time. Now it's written once.

The three call sites each still decide WHAT to ask (system prompt, user prompt, token budget) and
WHICH model override applies to them, but none of them know how to actually
reach OpenAI vs. Anthropic vs. OpenRouter. That knowledge lives here only.

OPENROUTER: proxies many providers (including several genuinely free models,
tagged with a ":free" slug suffix, e.g. "deepseek/deepseek-chat-v3.1:free")
behind a single OpenAI-compatible Chat Completions API. That means no new SDK
dependency — the `openai` package already used for the "openai" provider works
unchanged against OpenRouter, just pointed at a different base_url with a
different API key.

A single pinned ":free" model shares a rate-limited pool with every other
OpenRouter user of that model — this project hit that directly (a 30-question
eval run 429'd upstream on "z-ai/glm-5.2:free"). model="openrouter/free" is a
different thing: an OpenRouter-side router that randomly picks a capable model
from ~24 free ones per call, so load isn't concentrated on one model. No code
change needed here to use it — it's just a model string, same as any other —
but see .env.example for the tradeoff (model identity, and therefore answer
phrasing/quality, is no longer deterministic per call).

FAILURE MODE — deliberately NOT the same as reranking/rewriting/routing:
Those three degrade gracefully because they're optional optimizations sitting
in front of retrieval. This function IS the actual generation step; there's no
simpler fallback behind it. It raises on failure and never silently switches
providers — callers (generator.py) wrap it and turn the exception into a
clear, user-facing error instead.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from techdoc.config import settings

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# The SDK default is 10 minutes. A stalled stream must reach the user as an
# error well before that; this bounds the gap between reads, not the whole answer.
_STREAM_TIMEOUT_S = 60.0


@dataclass
class LLMResult:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    # The model that served the call. Differs from the requested slug for
    # routers such as "openrouter/free".
    model: str


def call_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    model: str | None = None,
    provider: str | None = None,
) -> str:
    """
    Call the configured LLM provider and return the raw response text.

    Args:
        system_prompt: The system/instruction prompt.
        user_prompt: The user-turn content.
        max_tokens: Output token budget.
        model: Defaults to settings.llm_model. Callers with their own model
            override (settings.rewrite_model, settings.query_plan_model) pass
            it explicitly here.
        provider: Defaults to settings.llm_provider. Exists mainly for tests;
            callers in this codebase don't override it today.

    Returns:
        Raw response text.

    Raises:
        Whatever the underlying SDK raises on failure (network error, auth
        error, rate limit, ...) — this function never swallows an error or
        falls back to a different provider.
    """
    provider = provider or settings.llm_provider
    model = model or settings.llm_model

    if provider == "anthropic":
        return _call_anthropic(system_prompt, user_prompt, model, max_tokens)
    elif provider == "openrouter":
        return _call_openrouter(system_prompt, user_prompt, model, max_tokens)
    else:
        return _call_openai(system_prompt, user_prompt, model, max_tokens)


def call_llm_with_usage(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    model: str | None = None,
    provider: str | None = None,
) -> LLMResult:
    """Same dispatch and failure behavior as call_llm, plus token counts."""
    provider = provider or settings.llm_provider
    model = model or settings.llm_model

    if provider == "anthropic":
        message = _anthropic_create(system_prompt, user_prompt, model, max_tokens)
        return LLMResult(
            text=_anthropic_text(message),
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            model=message.model,
        )

    client = _openrouter_client() if provider == "openrouter" else _openai_client()
    response = _chat_create(client, system_prompt, user_prompt, model, max_tokens)
    usage = response.usage
    return LLMResult(
        text=response.choices[0].message.content or "",
        input_tokens=usage.prompt_tokens if usage else None,
        output_tokens=usage.completion_tokens if usage else None,
        model=response.model,
    )


def stream_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    model: str | None = None,
    provider: str | None = None,
) -> Iterator[str]:
    """Same dispatch and failure behavior as call_llm, yielding text as it arrives."""
    provider = provider or settings.llm_provider
    model = model or settings.llm_model

    if provider == "anthropic":
        with _anthropic_client(timeout=_STREAM_TIMEOUT_S).messages.stream(
            model=model,
            max_tokens=max_tokens,
            temperature=0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            yield from stream.text_stream
        return

    make_client = _openrouter_client if provider == "openrouter" else _openai_client
    client = make_client(timeout=_STREAM_TIMEOUT_S)
    for chunk in _chat_create(client, system_prompt, user_prompt, model, max_tokens, stream=True):
        # Some providers send bookkeeping chunks with no choices or no content.
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def _openai_client(**kwargs: Any) -> Any:
    from openai import OpenAI
    from opik.integrations.openai import track_openai

    # track_openai wraps the SDK client so every completion becomes an "llm"
    # span under whatever @opik.track span is currently active — model, token
    # counts and cost included, none of which we'd get from a hand-rolled span.
    # This is why no call site in this codebase carries @opik.track(type="llm"):
    # instrumenting the same call twice would nest a duplicate span inside it.
    return track_openai(OpenAI(api_key=settings.openai_api_key, **kwargs))


def _openrouter_client(**kwargs: Any) -> Any:
    from openai import OpenAI
    from opik.integrations.openai import track_openai

    # Same OpenAI-compatible wire format, so the same Opik integration applies —
    # base_url is the only difference, and track_openai doesn't care about it.
    return track_openai(
        OpenAI(api_key=settings.openrouter_api_key, base_url=_OPENROUTER_BASE_URL, **kwargs)
    )


def _anthropic_client(**kwargs: Any) -> Any:
    from anthropic import Anthropic
    from opik.integrations.anthropic import track_anthropic

    return track_anthropic(Anthropic(api_key=settings.anthropic_api_key, **kwargs))


def _chat_create(
    client: Any,
    system_prompt: str,
    user_prompt: str,
    model: str,
    max_tokens: int,
    **kwargs: Any,
) -> Any:
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,  # 0 = deterministic — we want consistent, factual answers
        # not creative variation. Same query should give same answer.
        # Like disabling dithering on your ADC for stable readings.
        max_tokens=max_tokens,
        **kwargs,
    )


def _call_openai(system_prompt: str, user_prompt: str, model: str, max_tokens: int) -> str:
    """Call OpenAI API and return response text."""
    response = _chat_create(_openai_client(), system_prompt, user_prompt, model, max_tokens)
    return response.choices[0].message.content or ""


def _anthropic_create(system_prompt: str, user_prompt: str, model: str, max_tokens: int) -> Any:
    return _anthropic_client().messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0,
        system=system_prompt,
        messages=[
            {"role": "user", "content": user_prompt},
        ],
    )


def _anthropic_text(response: Any) -> str:
    from anthropic.types import TextBlock

    # A response block is a union — TextBlock, ThinkingBlock, ToolUseBlock and
    # others — and only TextBlock has `.text`. With this call's parameters (no
    # tools, no extended thinking) the first block is always a TextBlock, so
    # the old unconditional `.content[0].text` worked. It would break with an
    # opaque AttributeError the moment someone enables thinking or tools here.
    # Checking makes that a clear error instead, consistent with this module's
    # stated contract: raise on failure rather than degrade silently.
    block = response.content[0]
    if not isinstance(block, TextBlock):
        raise RuntimeError(
            f"Expected a text block from Anthropic, got {type(block).__name__}. "
            "This function assumes a plain text completion (no tool use, no "
            "extended thinking)."
        )
    return block.text


def _call_anthropic(system_prompt: str, user_prompt: str, model: str, max_tokens: int) -> str:
    """Call Anthropic API and return response text."""
    return _anthropic_text(_anthropic_create(system_prompt, user_prompt, model, max_tokens))


def _call_openrouter(system_prompt: str, user_prompt: str, model: str, max_tokens: int) -> str:
    """
    Call OpenRouter's API and return response text.

    OpenRouter speaks the OpenAI Chat Completions wire format, so this reuses
    the `openai` SDK client pointed at OpenRouter's base_url instead of a
    dedicated OpenRouter SDK.
    """
    response = _chat_create(_openrouter_client(), system_prompt, user_prompt, model, max_tokens)
    return response.choices[0].message.content or ""
