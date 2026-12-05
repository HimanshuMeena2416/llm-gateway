from __future__ import annotations

import pytest

from gateway.budget import BudgetLedger
from gateway.cache import ResponseCache
from gateway.engine import Engine
from gateway.limits import RateLimiter
from gateway.metrics import Metrics
from gateway.providers.base import Pricing
from gateway.providers.echo import EchoProvider
from gateway.resilience import BreakerPolicy, BreakerRegistry, RetryPolicy
from gateway.routing import Route, Router, Strategy, Target
from gateway.types import ChatRequest, Message


def make_request(prompt: str = "hello", **kwargs) -> ChatRequest:
    defaults = {"model": "fast", "messages": (Message("user", prompt),)}
    defaults.update(kwargs)
    return ChatRequest(**defaults)


def make_engine(
    *,
    providers: dict | None = None,
    targets: list[Target] | None = None,
    strategy: Strategy = Strategy.PRIORITY,
    retry: RetryPolicy | None = None,
    breaker_policy: BreakerPolicy | None = None,
    cache: ResponseCache | None = None,
    principals: dict | None = None,
    limiter: RateLimiter | None = None,
    budgets: BudgetLedger | None = None,
) -> Engine:
    providers = providers or {
        "primary": EchoProvider(name="primary", pricing=Pricing(1.0, 2.0)),
        "secondary": EchoProvider(name="secondary", pricing=Pricing(0.1, 0.2)),
    }
    targets = targets or [
        Target(provider="primary", model="m-primary", priority=0),
        Target(provider="secondary", model="m-secondary", priority=1),
    ]
    router = Router({"fast": Route("fast", tuple(targets), strategy)})
    return Engine(
        providers=providers,
        router=router,
        principals=principals or {},
        limiter=limiter or RateLimiter(),
        budgets=budgets or BudgetLedger(),
        cache=cache if cache is not None else ResponseCache(enabled=False),
        breakers=BreakerRegistry(breaker_policy or BreakerPolicy()),
        retry=retry or RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=False),
        metrics=Metrics(),
    )


@pytest.fixture
def engine() -> Engine:
    return make_engine()
