"""Anthropic Messages API adapter.

Two shape differences the gateway hides: the system prompt is a top-level
field rather than a message, and token counts come back as
``input_tokens``/``output_tokens``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from gateway.errors import ProviderError, ProviderTimeout
from gateway.providers.base import Pricing
from gateway.providers.http import HTTPProvider
from gateway.types import ChatRequest, ChatResponse, Usage

API_VERSION = "2023-06-01"


class AnthropicProvider(HTTPProvider):
    name = "anthropic"
    base_url = "https://api.anthropic.com/v1"
    supports_streaming = True

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("pricing", Pricing(3.00, 15.00))
        super().__init__(**kwargs)

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
            "Content-Type": "application/json",
        }

    def _payload(self, request: ChatRequest, model: str, stream: bool) -> dict:
        system_parts = [m.content for m in request.messages if m.role == "system"]
        turns = [
            {"role": "assistant" if m.role == "assistant" else "user", "content": m.content}
            for m in request.messages
            if m.role != "system"
        ]
        if not turns:
            turns = [{"role": "user", "content": " ".join(system_parts) or "Hello"}]

        payload: dict = {
            "model": model,
            "messages": turns,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": stream,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.stop:
            payload["stop_sequences"] = list(request.stop)
        return payload

    async def chat(self, request: ChatRequest, model: str) -> ChatResponse:
        body = await self._post(
            "/messages", self._payload(request, model, False), self._headers()
        )
        blocks = body.get("content")
        if not isinstance(blocks, list):
            raise ProviderError(
                f"{self.name}: unexpected response shape", provider=self.name
            )
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

        raw_usage = body.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("input_tokens", 0)),
            completion_tokens=int(raw_usage.get("output_tokens", 0)),
        )
        return ChatResponse(
            text=text,
            model=body.get("model", model),
            provider=self.name,
            usage=usage,
            finish_reason=_map_stop_reason(body.get("stop_reason")),
            cost_usd=self.pricing.cost(usage.prompt_tokens, usage.completion_tokens),
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        payload = self._payload(request, model, True)
        try:
            async with self.client.stream(
                "POST", f"{self.base_url}/messages", json=payload, headers=self._headers()
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._parse(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data:
                        continue
                    try:
                        event = json.loads(data)
                    except ValueError:
                        continue
                    if event.get("type") != "content_block_delta":
                        continue
                    piece = (event.get("delta") or {}).get("text")
                    if piece:
                        yield piece
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: {exc}", provider=self.name) from exc


def _map_stop_reason(reason: str | None) -> str:
    return {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
    }.get(reason or "", "stop")


__all__ = ["AnthropicProvider"]
