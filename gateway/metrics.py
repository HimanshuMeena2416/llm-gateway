"""Minimal Prometheus-compatible metrics.

Hand-rolled rather than pulling in ``prometheus_client``: the gateway needs
four metric shapes, and a dependency-free exposition endpoint keeps the install
footprint honest for something meant to sit on the hot path.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

Labels = tuple[tuple[str, str], ...]

#: Latency buckets in seconds, chosen for LLM calls (sub-second to a minute).
DEFAULT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


def _labels(pairs: dict[str, str] | None) -> Labels:
    if not pairs:
        return ()
    return tuple(sorted((k, str(v)) for k, v in pairs.items()))


def _render_labels(labels: Labels) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in labels)
    return "{" + inner + "}"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


@dataclass(slots=True)
class Counter:
    name: str
    help: str
    values: dict[Labels, float] = field(default_factory=lambda: defaultdict(float))

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        self.values[_labels(labels)] += amount

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} counter"]
        for labels, value in sorted(self.values.items()):
            lines.append(f"{self.name}{_render_labels(labels)} {value:g}")
        return lines


@dataclass(slots=True)
class Gauge:
    name: str
    help: str
    values: dict[Labels, float] = field(default_factory=dict)

    def set(self, value: float, **labels: str) -> None:
        self.values[_labels(labels)] = value

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} gauge"]
        for labels, value in sorted(self.values.items()):
            lines.append(f"{self.name}{_render_labels(labels)} {value:g}")
        return lines


@dataclass(slots=True)
class Histogram:
    name: str
    help: str
    buckets: tuple[float, ...] = DEFAULT_BUCKETS
    counts: dict[Labels, list[int]] = field(default_factory=dict)
    sums: dict[Labels, float] = field(default_factory=lambda: defaultdict(float))
    totals: dict[Labels, int] = field(default_factory=lambda: defaultdict(int))

    def observe(self, value: float, **labels: str) -> None:
        key = _labels(labels)
        counts = self.counts.setdefault(key, [0] * (len(self.buckets) + 1))
        index = len(self.buckets)
        for i, edge in enumerate(self.buckets):
            if value <= edge:
                index = i
                break
        counts[index] += 1
        self.sums[key] += value
        self.totals[key] += 1

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        for key, counts in sorted(self.counts.items()):
            cumulative = 0
            # counts carries one extra slot for the +Inf overflow bucket, so
            # pairing it against self.buckets is ragged by design.
            for edge, count in zip(self.buckets, counts, strict=False):
                cumulative += count
                labels = key + (("le", _fmt(edge)),)
                lines.append(f"{self.name}_bucket{_render_labels(labels)} {cumulative}")
            cumulative += counts[-1]
            labels = key + (("le", "+Inf"),)
            lines.append(f"{self.name}_bucket{_render_labels(labels)} {cumulative}")
            lines.append(f"{self.name}_sum{_render_labels(key)} {self.sums[key]:g}")
            lines.append(f"{self.name}_count{_render_labels(key)} {self.totals[key]}")
        return lines

    def quantile(self, q: float, **labels: str) -> float:
        """Approximate quantile from bucket counts (upper bound of the bucket)."""
        key = _labels(labels)
        counts = self.counts.get(key)
        if not counts:
            return 0.0
        total = self.totals[key]
        target = math.ceil(q * total)
        cumulative = 0
        for edge, count in zip(self.buckets, counts, strict=False):
            cumulative += count
            if cumulative >= target:
                return edge
        return float("inf")


class Metrics:
    """The gateway's metric set."""

    def __init__(self) -> None:
        self.requests = Counter(
            "llm_gateway_requests_total", "Requests by alias, provider and outcome."
        )
        self.attempts = Counter(
            "llm_gateway_provider_attempts_total", "Upstream attempts by provider and outcome."
        )
        self.tokens = Counter(
            "llm_gateway_tokens_total", "Tokens by provider and kind (prompt/completion)."
        )
        self.cost = Counter("llm_gateway_cost_usd_total", "Estimated spend in USD.")
        self.cache_events = Counter(
            "llm_gateway_cache_events_total", "Cache hits and misses."
        )
        self.latency = Histogram(
            "llm_gateway_request_duration_seconds", "End-to-end request latency."
        )
        self.upstream_latency = Histogram(
            "llm_gateway_upstream_duration_seconds", "Per-attempt upstream latency."
        )
        self.breaker_state = Gauge(
            "llm_gateway_circuit_state",
            "Circuit state per provider (0 closed, 1 half_open, 2 open).",
        )
        self.inflight = Gauge("llm_gateway_inflight_requests", "Requests in flight.")

    def render(self) -> str:
        blocks = [
            self.requests,
            self.attempts,
            self.tokens,
            self.cost,
            self.cache_events,
            self.latency,
            self.upstream_latency,
            self.breaker_state,
            self.inflight,
        ]
        lines: list[str] = []
        for block in blocks:
            lines.extend(block.render())
        return "\n".join(lines) + "\n"


def _fmt(value: float) -> str:
    return f"{value:g}"


__all__ = ["Counter", "DEFAULT_BUCKETS", "Gauge", "Histogram", "Metrics"]
