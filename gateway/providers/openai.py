"""OpenAI-compatible chat completions adapter.

Works unchanged against any vendor that clones the ``/v1/chat/completions``
shape (Groq, Together, Fireworks, vLLM, Ollama) by passing ``base_url``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from gateway.errors import ProviderError, ProviderTimeout
from gateway.providers.base import Pricing
from gateway.providers.http import HTTPProvider
from gateway.types import ChatRequest, ChatResponse, Usage


class OpenAIProvider(HTTPProvider):
    name = "openai"
    base_url = "https://api.openai.com/v1"
    supports_streaming = True

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("pricing", Pricing(0.15, 0.60))
        super().__init__(**kwargs)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _payload(self, request: ChatRequest, model: str, stream: bool) -> dict:
        payload: dict = {
            "model": model,
            "messages": [m.to_dict() for m in request.messages],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": stream,
        }
        if request.stop:
            payload["stop"] = list(request.stop)
        return payload

    async def chat(self, request: ChatRequest, model: str) -> ChatResponse:
        body = await self._post(
            "/chat/completions", self._payload(request, model, False), self._headers()
        )
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
            finish = choice.get("finish_reason") or "stop"
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"{self.name}: unexpected response shape", provider=self.name
            ) from exc

        raw_usage = body.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        )
        return ChatResponse(
            text=text,
            model=body.get("model", model),
            provider=self.name,
            usage=usage,
            finish_reason=finish,
            cost_usd=self.pricing.cost(usage.prompt_tokens, usage.completion_tokens),
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        payload = self._payload(request, model, True)
        try:
            async with self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._parse(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data in ("", "[DONE]"):
                        continue
                    try:
                        delta = json.loads(data)["choices"][0]["delta"]
                    except (ValueError, KeyError, IndexError):
                        continue
                    piece = delta.get("content")
                    if piece:
                        yield piece
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: {exc}", provider=self.name) from exc


__all__ = ["OpenAIProvider"]
