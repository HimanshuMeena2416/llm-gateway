"""Model aliases and target selection.

Callers ask for a *capability* (``fast``, ``smart``, ``cheap``), never a vendor
model id. That indirection is the whole point: swapping a provider, adding a
fallback or shifting traffic becomes a config change instead of a deploy of
every service that calls an LLM.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from gateway.errors import ConfigError


class Strategy(StrEnum):
    PRIORITY = "priority"          # strict order; later targets are fallbacks
    CHEAPEST = "cheapest"          # lowest projected cost first
    LOWEST_LATENCY = "lowest_latency"  # fastest observed p50 first
    ROUND_ROBIN = "round_robin"    # spread load evenly
    WEIGHTED = "weighted"          # deterministic weighted interleave


@dataclass(frozen=True, slots=True)
class Target:
    """One concrete (provider, model) pair behind an alias."""

    provider: str
    model: str
    weight: float = 1.0
    priority: int = 0

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.provider}/{self.model}"


@dataclass(frozen=True, slots=True)
class Route:
    alias: str
    targets: tuple[Target, ...]
    strategy: Strategy = Strategy.PRIORITY

    def __post_init__(self) -> None:
        if not self.targets:
            raise ConfigError(f"route {self.alias!r} has no targets")


@dataclass(slots=True)
class LatencyTracker:
    """Exponentially weighted moving average of observed latency.

    EWMA rather than a full histogram: the router only needs an ordering, and
    recent behaviour should dominate when a region starts degrading.
    """

    alpha: float = 0.3
    _values: dict[str, float] = field(default_factory=dict)

    def observe(self, provider: str, latency_ms: float) -> None:
        current = self._values.get(provider)
        if current is None:
            self._values[provider] = latency_ms
        else:
            self._values[provider] = self.alpha * latency_ms + (1 - self.alpha) * current

    def get(self, provider: str) -> float:
        # Unmeasured providers sort first so they get a chance to prove useful.
        return self._values.get(provider, 0.0)

    def snapshot(self) -> dict[str, float]:
        return {k: round(v, 2) for k, v in self._values.items()}


class Router:
    """Resolves an alias into an ordered list of targets to attempt."""

    def __init__(
        self,
        routes: dict[str, Route],
        *,
        latency: LatencyTracker | None = None,
    ) -> None:
        self._routes = routes
        self.latency = latency or LatencyTracker()
        self._cursors: dict[str, int] = {}

    @property
    def aliases(self) -> list[str]:
        return sorted(self._routes)

    def route(self, alias: str) -> Route | None:
        return self._routes.get(alias)

    def order(
        self,
        route: Route,
        *,
        cost_of: dict[str, float] | None = None,
    ) -> list[Target]:
        """Return targets in the order they should be attempted.

        The list is always a full permutation of the route's targets: the head
        is the preferred choice, the tail is the failover chain. Nothing is
        dropped, so a healthy-but-expensive provider still beats no answer.
        """
        targets = list(route.targets)

        if route.strategy is Strategy.PRIORITY:
            return sorted(targets, key=lambda t: (t.priority, t.provider, t.model))

        if route.strategy is Strategy.CHEAPEST:
            costs = cost_of or {}
            return sorted(
                targets, key=lambda t: (costs.get(t.provider, 0.0), t.priority, t.provider)
            )

        if route.strategy is Strategy.LOWEST_LATENCY:
            return sorted(
                targets,
                key=lambda t: (self.latency.get(t.provider), t.priority, t.provider),
            )

        if route.strategy is Strategy.ROUND_ROBIN:
            cursor = self._cursors.get(route.alias, 0)
            self._cursors[route.alias] = (cursor + 1) % len(targets)
            return targets[cursor:] + targets[:cursor]

        if route.strategy is Strategy.WEIGHTED:
            return self._weighted(route, targets)

        raise ConfigError(f"unknown strategy: {route.strategy}")  # pragma: no cover

    def _weighted(self, route: Route, targets: Sequence[Target]) -> list[Target]:
        """Deterministic weighted selection via a smooth-weighted counter.

        Each call advances a cursor by one and picks the target whose
        cumulative share is next owed a turn. Deterministic beats random here:
        traffic splits are reproducible in tests and in incident review.
        """
        total = sum(max(0.0, t.weight) for t in targets)
        if total <= 0:
            return list(targets)
        cursor = self._cursors.get(route.alias, 0)
        self._cursors[route.alias] = cursor + 1

        position = (cursor % 100) / 100.0 * total
        running = 0.0
        chosen = 0
        for index, target in enumerate(targets):
            running += max(0.0, target.weight)
            if position < running:
                chosen = index
                break
        ordered = [targets[chosen]]
        ordered.extend(t for i, t in enumerate(targets) if i != chosen)
        return ordered


__all__ = ["LatencyTracker", "Route", "Router", "Strategy", "Target"]
