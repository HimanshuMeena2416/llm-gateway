"""Per-key spend accounting with soft and hard caps.

Cost is tracked in a rolling window rather than a calendar period so a key
cannot burn a month's budget in the first hour and then sit idle. A soft cap
raises a warning the caller can see; a hard cap refuses the request, because
by the time you notice an overspend in a vendor dashboard the money is gone.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    """``0`` disables that cap."""

    hard_usd: float = 0.0
    soft_usd: float = 0.0
    window_s: float = 86_400.0


@dataclass(slots=True)
class BudgetState:
    spent_usd: float
    window_s: float
    hard_usd: float
    soft_usd: float
    over_soft: bool
    calls: int

    @property
    def remaining_usd(self) -> float:
        if self.hard_usd <= 0:
            return float("inf")
        return max(0.0, self.hard_usd - self.spent_usd)

    def as_dict(self) -> dict[str, object]:
        return {
            "spent_usd": round(self.spent_usd, 6),
            "hard_usd": self.hard_usd,
            "soft_usd": self.soft_usd,
            "remaining_usd": (
                None if self.remaining_usd == float("inf") else round(self.remaining_usd, 6)
            ),
            "over_soft_limit": self.over_soft,
            "calls_in_window": self.calls,
            "window_s": self.window_s,
        }


class BudgetLedger:
    def __init__(self) -> None:
        self._specs: dict[str, BudgetSpec] = {}
        self._events: dict[str, deque[tuple[float, float]]] = defaultdict(deque)

    def configure(self, key: str, spec: BudgetSpec) -> None:
        self._specs[key] = spec

    def spec(self, key: str) -> BudgetSpec:
        return self._specs.get(key, BudgetSpec())

    def _prune(self, key: str, *, now: float) -> None:
        spec = self.spec(key)
        events = self._events[key]
        cutoff = now - spec.window_s
        while events and events[0][0] < cutoff:
            events.popleft()

    def spent(self, key: str, *, now: float | None = None) -> float:
        now = time.time() if now is None else now
        self._prune(key, now=now)
        return sum(cost for _, cost in self._events[key])

    def state(self, key: str, *, now: float | None = None) -> BudgetState:
        now = time.time() if now is None else now
        spec = self.spec(key)
        spent = self.spent(key, now=now)
        return BudgetState(
            spent_usd=spent,
            window_s=spec.window_s,
            hard_usd=spec.hard_usd,
            soft_usd=spec.soft_usd,
            over_soft=bool(spec.soft_usd > 0 and spent >= spec.soft_usd),
            calls=len(self._events[key]),
        )

    def check(
        self, key: str, projected_usd: float = 0.0, *, now: float | None = None
    ) -> tuple[bool, str]:
        """Pre-flight gate. Returns ``(allowed, reason)``."""
        spec = self.spec(key)
        if spec.hard_usd <= 0:
            return True, ""
        spent = self.spent(key, now=now)
        if spent + projected_usd > spec.hard_usd:
            return False, (
                f"hard budget of ${spec.hard_usd:.4f} per {int(spec.window_s)}s exceeded "
                f"(spent ${spent:.4f}, this call ~${projected_usd:.4f})"
            )
        return True, ""

    def record(self, key: str, cost_usd: float, *, now: float | None = None) -> None:
        if cost_usd <= 0:
            return
        now = time.time() if now is None else now
        self._events[key].append((now, cost_usd))
        self._prune(key, now=now)

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {key: self.state(key).as_dict() for key in self._specs}


__all__ = ["BudgetLedger", "BudgetSpec", "BudgetState"]
