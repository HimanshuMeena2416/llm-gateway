"""Vendor adapter tests.

Driven through ``httpx.MockTransport``, so the real request-building and
response-parsing code runs against byte-level fixtures with no network. These
cover the two things adapters actually get wrong: shape translation, and
status-code classification (deciding what is worth retrying).
"""

from __future__ import annotations

import json

import httpx
import pytest

from gateway.errors import (
    AuthError,
    BadRequest,
    ProviderError,
    ProviderTimeout,
    RateLimited,
)
from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.openai import OpenAIProvider
from gateway.types import ChatRequest, Message

pytestmark = pytest.mark.asyncio

REQUEST = ChatRequest(
    model="alias",
    messages=(
        Message("system", "Be terse."),
        Message("user", "Why is the sky blue?"),
    ),
    max_tokens=64,
    temperature=0.0,
    stop=("END",),
)

OPENAI_OK = {
    "model": "gpt-4o-mini",
    "choices": [
        {"message": {"role": "assistant", "content": "Rayleigh scattering."},
         "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 21, "completion_tokens": 4},
}

ANTHROPIC_OK = {
    "model": "claude-sonnet-4-20250514",
    "content": [{"type": "text", "text": "Rayleigh scattering."}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 21, "output_tokens": 4},
}


def transport(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def responder(payload, status=200, headers=None):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        if isinstance(payload, str):
            return httpx.Response(status, text=payload, headers=headers or {})
        return httpx.Response(status, json=payload, headers=headers or {})

    return handler, captured


# ------------------------------------------------------------------ OpenAI


async def test_openai_builds_the_expected_request():
    handler, captured = responder(OPENAI_OK)
    provider = OpenAIProvider(api_key="sk-test", client=transport(handler))
    await provider.chat(REQUEST, "gpt-4o-mini")

    assert captured["url"].endswith("/v1/chat/completions")
    assert captured["headers"]["authorization"] == "Bearer sk-test"
    body = captured["body"]
    assert body["model"] == "gpt-4o-mini"
    assert body["max_tokens"] == 64
    assert body["stop"] == ["END"]
    assert body["stream"] is False
    # System messages stay inline for OpenAI.
    assert body["messages"][0] == {"role": "system", "content": "Be terse."}


async def test_openai_parses_text_usage_and_cost():
    handler, _ = responder(OPENAI_OK)
    provider = OpenAIProvider(api_key="sk-test", client=transport(handler))
    response = await provider.chat(REQUEST, "gpt-4o-mini")

    assert response.text == "Rayleigh scattering."
    assert response.provider == "openai"
    assert response.model == "gpt-4o-mini"
    assert response.usage.prompt_tokens == 21
    assert response.usage.completion_tokens == 4
    assert response.finish_reason == "stop"
    assert response.cost_usd == pytest.approx(
        (21 * 0.15 + 4 * 0.60) / 1_000_000
    )


async def test_openai_base_url_override_targets_a_compatible_vendor():
    handler, captured = responder(OPENAI_OK)
    provider = OpenAIProvider(
        api_key="k",
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        client=transport(handler),
    )
    await provider.chat(REQUEST, "llama-3.1-8b-instant")
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"


async def test_openai_streams_only_content_deltas():
    lines = [
        'data: {"choices":[{"delta":{"role":"assistant"}}]}',
        'data: {"choices":[{"delta":{"content":"Ray"}}]}',
        ": a comment line that must be ignored",
        'data: {"choices":[{"delta":{"content":"leigh"}}]}',
        "data: not-json",
        "data: [DONE]",
        "",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text="\n".join(lines), headers={"content-type": "text/event-stream"}
        )

    provider = OpenAIProvider(api_key="k", client=transport(handler))
    chunks = [c async for c in provider.stream(REQUEST, "gpt-4o-mini")]
    assert "".join(chunks) == "Rayleigh"


async def test_openai_malformed_body_is_a_provider_error():
    handler, _ = responder("<html>gateway timeout</html>")
    provider = OpenAIProvider(api_key="k", client=transport(handler))
    with pytest.raises(ProviderError, match="malformed JSON"):
        await provider.chat(REQUEST, "gpt-4o-mini")


async def test_openai_unexpected_shape_is_a_provider_error():
    handler, _ = responder({"choices": []})
    provider = OpenAIProvider(api_key="k", client=transport(handler))
    with pytest.raises(ProviderError, match="unexpected response shape"):
        await provider.chat(REQUEST, "gpt-4o-mini")


# --------------------------------------------------------------- Anthropic


async def test_anthropic_hoists_the_system_prompt_out_of_the_messages():
    handler, captured = responder(ANTHROPIC_OK)
    provider = AnthropicProvider(api_key="sk-ant", client=transport(handler))
    await provider.chat(REQUEST, "claude-sonnet-4-20250514")

    body = captured["body"]
    assert body["system"] == "Be terse."
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert body["stop_sequences"] == ["END"]
    assert captured["headers"]["x-api-key"] == "sk-ant"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"


async def test_anthropic_never_sends_an_empty_message_list():
    """A system-only request is legal upstream only if we synthesise a turn."""
    handler, captured = responder(ANTHROPIC_OK)
    provider = AnthropicProvider(api_key="k", client=transport(handler))
    system_only = ChatRequest(model="a", messages=(Message("system", "You are a bot."),))
    await provider.chat(system_only, "claude-sonnet-4-20250514")
    assert len(captured["body"]["messages"]) == 1
    assert captured["body"]["messages"][0]["role"] == "user"


async def test_anthropic_maps_usage_and_stop_reason_to_the_common_shape():
    handler, _ = responder(ANTHROPIC_OK)
    provider = AnthropicProvider(api_key="k", client=transport(handler))
    response = await provider.chat(REQUEST, "claude-sonnet-4-20250514")

    assert response.text == "Rayleigh scattering."
    assert response.usage.prompt_tokens == 21     # from input_tokens
    assert response.usage.completion_tokens == 4  # from output_tokens
    assert response.finish_reason == "stop"       # from end_turn


async def test_anthropic_max_tokens_maps_to_length():
    handler, _ = responder({**ANTHROPIC_OK, "stop_reason": "max_tokens"})
    provider = AnthropicProvider(api_key="k", client=transport(handler))
    response = await provider.chat(REQUEST, "claude-sonnet-4-20250514")
    assert response.finish_reason == "length"


async def test_anthropic_concatenates_multiple_text_blocks():
    payload = {
        **ANTHROPIC_OK,
        "content": [
            {"type": "text", "text": "Rayleigh "},
            {"type": "thinking", "thinking": "ignored"},
            {"type": "text", "text": "scattering."},
        ],
    }
    handler, _ = responder(payload)
    provider = AnthropicProvider(api_key="k", client=transport(handler))
    response = await provider.chat(REQUEST, "claude-sonnet-4-20250514")
    assert response.text == "Rayleigh scattering."


async def test_anthropic_streams_content_block_deltas():
    lines = [
        'data: {"type":"message_start"}',
        'data: {"type":"content_block_delta","delta":{"text":"Ray"}}',
        'data: {"type":"content_block_delta","delta":{"text":"leigh"}}',
        'data: {"type":"message_stop"}',
        "",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="\n".join(lines))

    provider = AnthropicProvider(api_key="k", client=transport(handler))
    chunks = [c async for c in provider.stream(REQUEST, "claude-sonnet-4-20250514")]
    assert "".join(chunks) == "Rayleigh"


# ------------------------------------------------- status classification


@pytest.mark.parametrize(
    ("status", "expected", "retryable"),
    [
        (400, BadRequest, False),
        (401, AuthError, False),
        (403, AuthError, False),
        (404, ProviderError, False),
        (429, RateLimited, True),
        (500, ProviderError, True),
        (502, ProviderError, True),
        (503, ProviderError, True),
        (529, ProviderError, True),
    ],
)
async def test_status_codes_map_to_the_right_retry_decision(status, expected, retryable):
    """Misclassifying a permanent 400 as retryable is how you triple a bill."""
    handler, _ = responder({"error": "nope"}, status=status)
    provider = OpenAIProvider(api_key="k", client=transport(handler))
    with pytest.raises(expected) as excinfo:
        await provider.chat(REQUEST, "gpt-4o-mini")
    assert excinfo.value.retryable is retryable
    assert excinfo.value.provider == "openai"


async def test_retry_after_header_is_honoured():
    handler, _ = responder({}, status=429, headers={"retry-after": "7.5"})
    provider = OpenAIProvider(api_key="k", client=transport(handler))
    with pytest.raises(RateLimited) as excinfo:
        await provider.chat(REQUEST, "gpt-4o-mini")
    assert excinfo.value.retry_after == pytest.approx(7.5)


async def test_a_garbage_retry_after_header_falls_back_to_one_second():
    handler, _ = responder({}, status=429, headers={"retry-after": "soon"})
    provider = OpenAIProvider(api_key="k", client=transport(handler))
    with pytest.raises(RateLimited) as excinfo:
        await provider.chat(REQUEST, "gpt-4o-mini")
    assert excinfo.value.retry_after == 1.0


async def test_a_timeout_is_retryable_and_reports_504():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    provider = OpenAIProvider(api_key="k", client=transport(handler))
    with pytest.raises(ProviderTimeout) as excinfo:
        await provider.chat(REQUEST, "gpt-4o-mini")
    assert excinfo.value.retryable is True
    assert excinfo.value.status == 504


async def test_a_transport_error_is_a_retryable_provider_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = OpenAIProvider(api_key="k", client=transport(handler))
    with pytest.raises(ProviderError, match="transport error") as excinfo:
        await provider.chat(REQUEST, "gpt-4o-mini")
    assert excinfo.value.retryable is True


async def test_a_missing_api_key_is_rejected_at_construction():
    with pytest.raises(AuthError, match="missing API key"):
        OpenAIProvider(api_key="")


async def test_the_provider_closes_only_clients_it_owns():
    """An injected client belongs to the caller; closing it would be rude."""
    client = transport(responder(OPENAI_OK)[0])
    provider = OpenAIProvider(api_key="k", client=client)
    await provider.close()
    assert client.is_closed is False

    owner = OpenAIProvider(api_key="k")
    _ = owner.client
    await owner.close()
