"""Core request/response types shared by every provider adapter.

The gateway speaks one internal dialect. Adapters translate to and from
whatever a vendor happens to want, so routing, caching and accounting never
have to care who is about to serve the request.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        return d


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """A normalised chat completion request.

    ``model`` is the *alias* the caller asked for (e.g. ``fast``), not the
    vendor model id. The router resolves aliases to concrete targets.
    """

    model: str
    messages: tuple[Message, ...]
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ChatRequest:
        raw_messages = payload.get("messages") or []
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("'messages' must be a non-empty list")
        messages = []
        for item in raw_messages:
            if not isinstance(item, dict):
                raise ValueError("each message must be an object")
            role = item.get("role")
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"unsupported role: {role!r}")
            content = item.get("content")
            if not isinstance(content, str):
                raise ValueError("message 'content' must be a string")
            messages.append(Message(role=role, content=content, name=item.get("name")))

        model = payload.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("'model' is required")

        stop = payload.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]

        return cls(
            model=model,
            messages=tuple(messages),
            max_tokens=int(payload.get("max_tokens", 512)),
            temperature=float(payload.get("temperature", 0.0)),
            top_p=float(payload.get("top_p", 1.0)),
            stop=tuple(stop),
            stream=bool(payload.get("stream", False)),
        )

    def cache_key(self) -> str:
        """Content address for the request.

        Deliberately excludes ``stream`` and ``metadata``: a streamed and a
        buffered call for the same prompt should share a cache entry.
        """
        payload = {
            "model": self.model,
            "messages": [m.to_dict() for m in self.messages],
            "max_tokens": self.max_tokens,
            "temperature": round(self.temperature, 6),
            "top_p": round(self.top_p, 6),
            "stop": list(self.stop),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def prompt_text(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
        )


@dataclass(slots=True)
class ChatResponse:
    text: str
    model: str
    provider: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    cost_usd: float = 0.0
    cached: bool = False
    attempts: int = 1
    latency_ms: float = 0.0
    created: int = field(default_factory=lambda: int(time.time()))

    def to_openai_dict(self, request_id: str) -> dict[str, Any]:
        """Render in the shape an OpenAI SDK client expects."""
        return {
            "id": request_id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": self.text},
                    "finish_reason": self.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            },
            "x_gateway": {
                "provider": self.provider,
                "cached": self.cached,
                "attempts": self.attempts,
                "latency_ms": round(self.latency_ms, 2),
                "cost_usd": round(self.cost_usd, 8),
            },
        }

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["usage"] = {
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.total_tokens,
        }
        return d


Chunk = str
Stream = Iterator[Chunk]


def estimate_tokens(text: str) -> int:
    """Cheap, provider-independent token estimate.

    Used for *pre-flight* budget and rate-limit decisions, where waiting for a
    real tokeniser would mean paying for the call we are trying to refuse.
    Roughly 4 characters per token, with a floor of 1 for non-empty input.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_request_tokens(request: ChatRequest) -> int:
    body = estimate_tokens(request.prompt_text())
    # 4 tokens of per-message framing overhead is the usual rule of thumb.
    return body + 4 * len(request.messages)


__all__ = [
    "ChatRequest",
    "ChatResponse",
    "Chunk",
    "Message",
    "Role",
    "Stream",
    "Usage",
    "estimate_request_tokens",
    "estimate_tokens",
]
