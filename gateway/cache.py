"""Content-addressed response cache with TTL and LRU eviction.

Only deterministic requests are cacheable. Serving a cached completion for
``temperature > 0`` would silently turn a sampling endpoint into a constant,
so the policy refuses to store those at all.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

from gateway.types import ChatRequest, ChatResponse


@dataclass(slots=True)
class _Entry:
    response: ChatResponse
    expires_at: float


@dataclass(slots=True)
class CacheStats:
    hits: int = 0
    misses: int = 0
    stores: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "stores": self.stores,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "hit_rate": round(self.hit_rate, 4),
        }


class ResponseCache:
    def __init__(
        self,
        *,
        max_entries: int = 1024,
        ttl_s: float = 300.0,
        enabled: bool = True,
        max_temperature: float = 0.0,
    ) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.enabled = enabled
        self.max_temperature = max_temperature
        self.stats = CacheStats()
        self._entries: OrderedDict[str, _Entry] = OrderedDict()

    def cacheable(self, request: ChatRequest) -> bool:
        return self.enabled and request.temperature <= self.max_temperature

    def get(self, request: ChatRequest, *, now: float | None = None) -> ChatResponse | None:
        if not self.cacheable(request):
            return None
        now = time.monotonic() if now is None else now
        key = request.cache_key()
        entry = self._entries.get(key)
        if entry is None:
            self.stats.misses += 1
            return None
        if entry.expires_at <= now:
            del self._entries[key]
            self.stats.expirations += 1
            self.stats.misses += 1
            return None
        self._entries.move_to_end(key)
        self.stats.hits += 1
        # A cache hit costs nothing and took no upstream time; say so honestly
        # rather than replaying the original call's numbers into the metrics.
        return ChatResponse(
            text=entry.response.text,
            model=entry.response.model,
            provider=entry.response.provider,
            usage=entry.response.usage,
            finish_reason=entry.response.finish_reason,
            cost_usd=0.0,
            cached=True,
            attempts=0,
            latency_ms=0.0,
            created=entry.response.created,
        )

    def put(
        self, request: ChatRequest, response: ChatResponse, *, now: float | None = None
    ) -> None:
        if not self.cacheable(request):
            return
        now = time.monotonic() if now is None else now
        key = request.cache_key()
        self._entries[key] = _Entry(response=response, expires_at=now + self.ttl_s)
        self._entries.move_to_end(key)
        self.stats.stores += 1
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.stats.evictions += 1

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


__all__ = ["CacheStats", "ResponseCache"]
