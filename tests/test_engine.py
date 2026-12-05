"""End-to-end behaviour of the request pipeline, with faults injected at the
provider boundary rather than mocked out of the code path.
"""

from __future__ import annotations

import pytest

from gateway.budget import BudgetLedger, BudgetSpec
from gateway.cache import ResponseCache
from gateway.engine import Principal
from gateway.errors import (
    AllProvidersFailed,
    AuthError,
    BudgetExceeded,
    NoRouteError,
    RateLimited,
)
from gateway.limits import LimitSpec, RateLimiter
from gateway.providers.base import Pricing
from gateway.providers.echo import EchoProvider
from gateway.resilience import BreakerPolicy, RetryPolicy, State
from gateway.routing import Strategy
from tests.conftest import make_engine, make_request

pytestmark = pytest.mark.asyncio


async def test_happy_path_hits_the_first_target():
    engine = make_engine()
    response = await engine.complete(make_request("ping"))
    assert response.provider == "primary"
    assert "ping" in response.text
    assert response.usage.total_tokens > 0
    assert response.cost_usd > 0


async def test_retries_within_a_provider_before_failing_over():
    """Two transient faults, three attempts allowed: no failover needed."""
    primary = EchoProvider(name="primary", fail_times=2)
    secondary = EchoProvider(name="secondary")
    engine = make_engine(providers={"primary": primary, "secondary": secondary})
    response = await engine.complete(make_request())
    assert response.provider == "primary"
    assert primary.calls == 3
    assert secondary.calls == 0
    assert response.attempts == 3


async def test_fails_over_once_a_provider_is_exhausted():
    primary = EchoProvider(name="primary", always_fail=True)
    secondary = EchoProvider(name="secondary")
    engine = make_engine(providers={"primary": primary, "secondary": secondary})
    response = await engine.complete(make_request())
    assert response.provider == "secondary"
    assert primary.calls == 3  # retry budget spent, then moved on


async def test_non_retryable_failures_skip_the_retry_budget():
    """A 400 is final: retrying it only burns latency and quota."""
    primary = EchoProvider(name="primary", always_fail=True, fault="bad_request")
    secondary = EchoProvider(name="secondary")
    engine = make_engine(providers={"primary": primary, "secondary": secondary})
    response = await engine.complete(make_request())
    assert primary.calls == 1  # tried once, not three times
    assert response.provider == "secondary"


async def test_all_targets_failing_raises_with_per_provider_detail():
    engine = make_engine(
        providers={
            "primary": EchoProvider(name="primary", always_fail=True),
            "secondary": EchoProvider(name="secondary", always_fail=True, fault="timeout"),
        }
    )
    with pytest.raises(AllProvidersFailed) as excinfo:
        await engine.complete(make_request())
    failures = excinfo.value.failures
    assert set(failures) == {"primary", "secondary"}
    assert "timeout" in failures["secondary"]


async def test_an_open_circuit_is_skipped_without_a_network_call():
    primary = EchoProvider(name="primary", always_fail=True)
    secondary = EchoProvider(name="secondary")
    engine = make_engine(
        providers={"primary": primary, "secondary": secondary},
        breaker_policy=BreakerPolicy(failure_threshold=2, reset_timeout_s=60.0),
        retry=RetryPolicy(max_attempts=2, base_delay_s=0.0, jitter=False),
    )
    await engine.complete(make_request("one"))
    assert engine.breakers.get("primary").state is State.OPEN

    calls_before = primary.calls
    response = await engine.complete(make_request("two"))
    assert response.provider == "secondary"
    assert primary.calls == calls_before  # never touched


async def test_upstream_429_is_retried_using_the_providers_retry_after():
    primary = EchoProvider(name="primary", fail_times=1, fault="rate_limit")
    engine = make_engine(providers={"primary": primary, "secondary": EchoProvider(name="secondary")})
    response = await engine.complete(make_request())
    assert response.provider == "primary"
    assert primary.calls == 2


async def test_cache_hit_skips_the_provider_entirely():
    primary = EchoProvider(name="primary")
    engine = make_engine(
        providers={"primary": primary, "secondary": EchoProvider(name="secondary")},
        cache=ResponseCache(enabled=True, ttl_s=60),
    )
    first = await engine.complete(make_request("same"))
    second = await engine.complete(make_request("same"))
    assert first.cached is False
    assert second.cached is True
    assert second.text == first.text
    assert primary.calls == 1
    assert second.cost_usd == 0.0


async def test_rate_limited_callers_never_reach_a_provider():
    primary = EchoProvider(name="primary")
    limiter = RateLimiter()
    limiter.configure("team", LimitSpec(rpm=1))
    engine = make_engine(
        providers={"primary": primary, "secondary": EchoProvider(name="secondary")},
        principals={"secret": Principal(key_id="team")},
        limiter=limiter,
    )
    await engine.complete(make_request("a"), api_key="secret")
    with pytest.raises(RateLimited) as excinfo:
        await engine.complete(make_request("b"), api_key="secret")
    assert excinfo.value.retry_after > 0
    assert primary.calls == 1


async def test_budget_exhaustion_blocks_before_spending():
    primary = EchoProvider(name="primary", pricing=Pricing(1000.0, 1000.0))
    budgets = BudgetLedger()
    budgets.configure("team", BudgetSpec(hard_usd=0.0001, window_s=3600))
    engine = make_engine(
        providers={"primary": primary, "secondary": EchoProvider(name="secondary")},
        principals={"secret": Principal(key_id="team")},
        budgets=budgets,
    )
    with pytest.raises(BudgetExceeded):
        await engine.complete(make_request(), api_key="secret")
    assert primary.calls == 0


async def test_spend_accumulates_against_the_key():
    budgets = BudgetLedger()
    budgets.configure("team", BudgetSpec(hard_usd=100.0))
    engine = make_engine(
        principals={"secret": Principal(key_id="team")}, budgets=budgets
    )
    await engine.complete(make_request("a"), api_key="secret")
    await engine.complete(make_request("b"), api_key="secret")
    assert budgets.state("team").calls == 2
    assert budgets.state("team").spent_usd > 0


async def test_unknown_key_is_rejected_when_keys_are_configured():
    engine = make_engine(principals={"good": Principal(key_id="team")})
    with pytest.raises(AuthError):
        await engine.complete(make_request(), api_key="bad")
    with pytest.raises(AuthError):
        await engine.complete(make_request(), api_key=None)


async def test_keys_can_be_scoped_to_specific_aliases():
    engine = make_engine(
        principals={"k": Principal(key_id="team", allowed_aliases=frozenset({"other"}))}
    )
    with pytest.raises(AuthError, match="may not use alias"):
        await engine.complete(make_request(), api_key="k")


async def test_unknown_alias_lists_what_is_available():
    engine = make_engine()
    with pytest.raises(NoRouteError, match="fast"):
        await engine.complete(make_request(model="nope"))


async def test_cheapest_strategy_picks_the_cheaper_provider():
    engine = make_engine(
        providers={
            "primary": EchoProvider(name="primary", pricing=Pricing(10.0, 10.0)),
            "secondary": EchoProvider(name="secondary", pricing=Pricing(0.1, 0.1)),
        },
        strategy=Strategy.CHEAPEST,
    )
    response = await engine.complete(make_request())
    assert response.provider == "secondary"


async def test_streaming_yields_chunks_that_reassemble_the_answer():
    engine = make_engine()
    chunks = [c async for c in engine.stream(make_request("stream me"))]
    assert len(chunks) > 1
    assert "stream me" in "".join(chunks)


async def test_streaming_fails_over_before_the_first_byte():
    engine = make_engine(
        providers={
            "primary": EchoProvider(name="primary", always_fail=True),
            "secondary": EchoProvider(name="secondary", reply="from secondary"),
        }
    )
    text = "".join([c async for c in engine.stream(make_request())])
    assert "from secondary" in text


async def test_metrics_record_outcomes_and_tokens():
    engine = make_engine()
    await engine.complete(make_request())
    rendered = engine.metrics.render()
    assert 'llm_gateway_requests_total{alias="fast",outcome="success",provider="primary"}' in rendered
    assert "llm_gateway_tokens_total" in rendered
    assert "llm_gateway_request_duration_seconds_bucket" in rendered


async def test_health_reports_circuits_cache_and_budgets():
    engine = make_engine()
    await engine.complete(make_request())
    health = engine.health()
    assert health["status"] == "ok"
    assert health["aliases"] == ["fast"]
    assert "primary" in health["circuits"]
    assert health["inflight"] == 0
