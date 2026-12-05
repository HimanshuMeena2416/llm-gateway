"""Token-bucket rate limiting.

Two dimensions matter for LLM traffic and they behave differently:

* **requests per minute** — integral, one unit per call.
* **tokens per minute** — the quantity vendors actually meter, and the one that
  must be charged *before* the call (estimated) and reconciled *after* it
  (actual), because a request can legally consume far more than it predicted.

Buckets refill continuously rather than resetting on a window boundary, which
avoids the stampede you get at the top of every minute with fixed windows.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass


class TokenBucket:
    """A classic leaky bucket.

    ``capacity`` is the burst allowance; ``refill_per_sec`` the sustained rate.
    The bucket starts full.

    Every method takes an optional ``now``, and the constructor takes the clock
    origin. Passing both is how the tests drive elapsed time without sleeping;
    omitting both uses :func:`time.monotonic`.
    """

    __slots__ = ("capacity", "refill_per_sec", "tokens", "updated")

    def __init__(
        self, capacity: float, refill_per_sec: float, *, now: float | None = None
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_per_sec <= 0:
            raise ValueError("refill_per_sec must be positive")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.updated = time.monotonic() if now is None else float(now)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"TokenBucket(capacity={self.capacity:g}, "
            f"refill_per_sec={self.refill_per_sec:g}, tokens={self.tokens:.2f})"
        )

    def _refill(self, now: float) -> None:
        elapsed = now - self.updated
        if elapsed <= 0:
            return
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        self.updated = now

    def try_consume(self, amount: float, *, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        self._refill(now)
        if self.tokens >= amount:
            self.tokens -= amount
            return True
        return False

    def charge(self, amount: float, *, now: float | None = None) -> None:
        """Deduct unconditionally, allowing the bucket to go negative.

        Used to reconcile actual token usage after a call: refusing to let the
        bucket go into debt would quietly under-count real consumption.
        """
        now = time.monotonic() if now is None else now
        self._refill(now)
        self.tokens -= amount

    def retry_after(self, amount: float, *, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        self._refill(now)
        deficit = amount - self.tokens
        if deficit <= 0:
            return 0.0
        return deficit / self.refill_per_sec


@dataclass(frozen=True, slots=True)
class LimitSpec:
    """Declarative limits. ``0`` means unlimited on that axis."""

    rpm: int = 0
    tpm: int = 0
    burst_multiplier: float = 1.0

    @property
    def unlimited(self) -> bool:
        return self.rpm <= 0 and self.tpm <= 0


class RateLimiter:
    """Keyed pair of buckets, guarded by a lock so refills stay consistent."""

    def __init__(self) -> None:
        self._request_buckets: dict[str, TokenBucket] = {}
        self._token_buckets: dict[str, TokenBucket] = {}
        self._specs: dict[str, LimitSpec] = {}
        self._lock = asyncio.Lock()

    def configure(self, key: str, spec: LimitSpec) -> None:
        self._specs[key] = spec
        self._request_buckets.pop(key, None)
        self._token_buckets.pop(key, None)
        if spec.rpm > 0:
            self._request_buckets[key] = TokenBucket(
                capacity=max(1.0, spec.rpm * spec.burst_multiplier),
                refill_per_sec=spec.rpm / 60.0,
            )
        if spec.tpm > 0:
            self._token_buckets[key] = TokenBucket(
                capacity=max(1.0, spec.tpm * spec.burst_multiplier),
                refill_per_sec=spec.tpm / 60.0,
            )

    def spec(self, key: str) -> LimitSpec:
        return self._specs.get(key, LimitSpec())

    async def acquire(self, key: str, estimated_tokens: int) -> tuple[bool, float]:
        """Reserve capacity. Returns ``(allowed, retry_after_seconds)``.

        Both buckets must admit the call. If the token bucket refuses after the
        request bucket already paid, the request unit is refunded so a throttled
        caller is not charged twice for one rejection.
        """
        spec = self._specs.get(key)
        if spec is None or spec.unlimited:
            return True, 0.0

        async with self._lock:
            req_bucket = self._request_buckets.get(key)
            tok_bucket = self._token_buckets.get(key)

            if req_bucket is not None and not req_bucket.try_consume(1):
                return False, round(req_bucket.retry_after(1), 3)

            if tok_bucket is not None and not tok_bucket.try_consume(estimated_tokens):
                if req_bucket is not None:
                    req_bucket.tokens = min(req_bucket.capacity, req_bucket.tokens + 1)
                return False, round(tok_bucket.retry_after(estimated_tokens), 3)

        return True, 0.0

    async def reconcile(self, key: str, estimated_tokens: int, actual_tokens: int) -> None:
        """Settle the difference between the estimate and reality."""
        delta = actual_tokens - estimated_tokens
        if delta == 0:
            return
        async with self._lock:
            bucket = self._token_buckets.get(key)
            if bucket is None:
                return
            if delta > 0:
                bucket.charge(delta)
            else:
                bucket.tokens = min(bucket.capacity, bucket.tokens - delta)

    def snapshot(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        now = time.monotonic()
        for key in self._specs:
            entry: dict[str, float] = {}
            if (b := self._request_buckets.get(key)) is not None:
                b._refill(now)
                entry["requests_available"] = round(b.tokens, 2)
            if (b := self._token_buckets.get(key)) is not None:
                b._refill(now)
                entry["tokens_available"] = round(b.tokens, 2)
            out[key] = entry
        return out


__all__ = ["LimitSpec", "RateLimiter", "TokenBucket"]
