"""Circuit breaking and retry policy.

A gateway that only retries makes outages worse: every caller hammers the dead
provider until its own timeout. The breaker is what converts a provider outage
from "slow failure for everyone" into "instant failover".

States
------
``closed``     — normal. Consecutive failures are counted.
``open``       — parked. Calls are rejected without touching the network until
                 ``reset_timeout`` elapses.
``half_open``  — probing. A limited number of trial calls are admitted; enough
                 successes close the breaker, one failure re-opens it with an
                 exponentially longer cooldown.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from enum import StrEnum


class State(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class BreakerPolicy:
    failure_threshold: int = 5
    success_threshold: int = 2
    reset_timeout_s: float = 20.0
    max_reset_timeout_s: float = 300.0
    half_open_max_calls: int = 3


@dataclass(slots=True)
class CircuitBreaker:
    """Per-provider breaker. One instance guards one upstream."""

    name: str
    policy: BreakerPolicy = field(default_factory=BreakerPolicy)
    state: State = State.CLOSED
    failures: int = 0
    successes: int = 0
    consecutive_trips: int = 0
    opened_at: float = 0.0
    half_open_calls: int = 0
    total_rejections: int = 0

    def _cooldown(self) -> float:
        """Exponential backoff on repeated trips, capped."""
        factor = 2 ** max(0, self.consecutive_trips - 1)
        return min(self.policy.reset_timeout_s * factor, self.policy.max_reset_timeout_s)

    def allows(self, *, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if self.state is State.CLOSED:
            return True
        if self.state is State.OPEN:
            if now - self.opened_at >= self._cooldown():
                self.state = State.HALF_OPEN
                self.successes = 0
                # This very call is the first probe; counting it here is what
                # keeps half_open_max_calls honest.
                self.half_open_calls = 1
                return True
            self.total_rejections += 1
            return False
        # half_open: admit a bounded number of probes
        if self.half_open_calls < self.policy.half_open_max_calls:
            self.half_open_calls += 1
            return True
        self.total_rejections += 1
        return False

    def record_success(self) -> None:
        if self.state is State.HALF_OPEN:
            self.successes += 1
            if self.successes >= self.policy.success_threshold:
                self._close()
            return
        self.failures = 0

    def record_failure(self, *, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.state is State.HALF_OPEN:
            self._open(now)
            return
        self.failures += 1
        if self.failures >= self.policy.failure_threshold:
            self._open(now)

    def _open(self, now: float) -> None:
        self.state = State.OPEN
        self.opened_at = now
        self.consecutive_trips += 1
        self.failures = 0
        self.successes = 0
        self.half_open_calls = 0

    def _close(self) -> None:
        self.state = State.CLOSED
        self.failures = 0
        self.successes = 0
        self.consecutive_trips = 0
        self.half_open_calls = 0

    def snapshot(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "failures": self.failures,
            "trips": self.consecutive_trips,
            "rejections": self.total_rejections,
            "cooldown_s": round(self._cooldown(), 2) if self.state is State.OPEN else 0.0,
        }


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential backoff with full jitter.

    Full jitter (``U(0, delay)`` rather than ``delay``) is what stops a fleet of
    gateway workers from retrying in lockstep after a shared blip.
    """

    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 8.0
    jitter: bool = True

    def delay_for(self, attempt: int, *, rng: random.Random | None = None) -> float:
        raw = min(self.base_delay_s * (2 ** max(0, attempt - 1)), self.max_delay_s)
        if not self.jitter:
            return raw
        return (rng or random).uniform(0.0, raw)


async def sleep(seconds: float) -> None:
    if seconds > 0:
        await asyncio.sleep(seconds)


class BreakerRegistry:
    def __init__(self, policy: BreakerPolicy | None = None) -> None:
        self.policy = policy or BreakerPolicy()
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str) -> CircuitBreaker:
        breaker = self._breakers.get(name)
        if breaker is None:
            breaker = CircuitBreaker(name=name, policy=self.policy)
            self._breakers[name] = breaker
        return breaker

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {name: b.snapshot() for name, b in self._breakers.items()}


__all__ = [
    "BreakerPolicy",
    "BreakerRegistry",
    "CircuitBreaker",
    "RetryPolicy",
    "State",
    "sleep",
]
