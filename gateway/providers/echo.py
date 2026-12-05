"""Deterministic in-process provider.

This is the reason the test suite and the demo both run with no API keys and no
network. It is also how failover is tested honestly: faults are configured, not
mocked out of the code path under test.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator

from gateway.errors import BadRequest, ProviderError, ProviderTimeout, RateLimited
from gateway.providers.base import BaseProvider, Pricing
from gateway.types import ChatRequest, ChatResponse, Usage, estimate_request_tokens


class EchoProvider(BaseProvider):
    """Answers from the prompt itself, with optional injected faults.

    Parameters
    ----------
    fail_times:
        Number of leading calls that raise before the provider starts working.
        Models a provider that is briefly unhealthy.
    always_fail:
        Never succeed. Models a dead region.
    fault:
        ``"error"`` (retryable), ``"timeout"``, ``"rate_limit"``, or
        ``"bad_request"`` (permanent -- must not be retried).
    latency_s:
        Artificial delay per call.
    """

    supports_streaming = True

    def __init__(
        self,
        *,
        name: str = "echo",
        pricing: Pricing | None = None,
        fail_times: int = 0,
        always_fail: bool = False,
        fault: str = "error",
        latency_s: float = 0.0,
        reply: str | None = None,
    ) -> None:
        super().__init__(name=name, pricing=pricing or Pricing(0.5, 1.5))
        self.fail_times = fail_times
        self.always_fail = always_fail
        self.fault = fault
        self.latency_s = latency_s
        self.reply = reply
        self.calls = 0

    def _maybe_fail(self) -> None:
        self.calls += 1
        should_fail = self.always_fail or self.calls <= self.fail_times
        if not should_fail:
            return
        if self.fault == "timeout":
            raise ProviderTimeout(f"{self.name}: simulated timeout", provider=self.name)
        if self.fault == "bad_request":
            raise BadRequest(f"{self.name}: simulated invalid request", provider=self.name)
        if self.fault == "rate_limit":
            raise RateLimited(
                f"{self.name}: simulated upstream 429",
                retry_after=0.01,
                provider=self.name,
            )
        raise ProviderError(f"{self.name}: simulated failure", provider=self.name)

    def _answer(self, request: ChatRequest, model: str) -> str:
        if self.reply is not None:
            return self.reply
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"),
            "",
        )
        digest = hashlib.sha256(
            f"{self.name}|{model}|{request.cache_key()}".encode()
        ).hexdigest()[:8]
        return f"[{self.name}:{model}:{digest}] {last_user}"

    async def chat(self, request: ChatRequest, model: str) -> ChatResponse:
        self._maybe_fail()
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        text = self._answer(request, model)
        usage = Usage(
            prompt_tokens=estimate_request_tokens(request),
            completion_tokens=max(1, len(text) // 4),
        )
        return ChatResponse(
            text=text,
            model=model,
            provider=self.name,
            usage=usage,
            cost_usd=self.pricing.cost(usage.prompt_tokens, usage.completion_tokens),
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        response = await self.chat(request, model)
        for word in response.text.split(" "):
            if self.latency_s:
                await asyncio.sleep(self.latency_s / 10)
            yield word + " "


__all__ = ["EchoProvider"]
