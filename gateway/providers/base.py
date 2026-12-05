"""Provider contract.

Every adapter is an async object with one required method, ``chat``, plus an
optional ``stream``. Keeping the surface this small is what makes failover
across heterogeneous vendors possible.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from gateway.types import ChatRequest, ChatResponse


@dataclass(frozen=True, slots=True)
class Pricing:
    """USD per 1M tokens, the unit every vendor publishes."""

    prompt_per_mtok: float = 0.0
    completion_per_mtok: float = 0.0

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.prompt_per_mtok
            + completion_tokens * self.completion_per_mtok
        ) / 1_000_000


@runtime_checkable
class Provider(Protocol):
    """Structural type for an upstream LLM."""

    name: str
    pricing: Pricing
    supports_streaming: bool

    async def chat(self, request: ChatRequest, model: str) -> ChatResponse:
        """Run one completion against the concrete vendor ``model``."""
        ...

    async def stream(
        self, request: ChatRequest, model: str
    ) -> AsyncIterator[str]:  # pragma: no cover - optional
        ...

    async def close(self) -> None:  # pragma: no cover - optional
        ...


class BaseProvider:
    """Shared plumbing: naming, pricing, and a default non-streaming ``stream``.

    Subclasses that cannot stream natively inherit an implementation that
    buffers then yields once, so callers never need to branch.
    """

    name = "base"
    supports_streaming = False

    def __init__(self, *, name: str | None = None, pricing: Pricing | None = None) -> None:
        if name:
            self.name = name
        self.pricing = pricing or Pricing()

    async def chat(self, request: ChatRequest, model: str) -> ChatResponse:
        raise NotImplementedError

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        response = await self.chat(request, model)
        yield response.text

    async def close(self) -> None:
        return None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r}>"


__all__ = ["BaseProvider", "Pricing", "Provider"]
