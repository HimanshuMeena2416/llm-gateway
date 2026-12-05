"""Offline walkthrough of every behaviour the gateway claims.

No API keys, no network, no mocks: faults are configured on the in-process
``EchoProvider`` so the real pipeline runs end to end.

    python examples/demo.py
"""

from __future__ import annotations

import asyncio

from gateway.budget import BudgetLedger, BudgetSpec
from gateway.cache import ResponseCache
from gateway.engine import Engine, Principal
from gateway.errors import AllProvidersFailed, BudgetExceeded, RateLimited
from gateway.limits import LimitSpec, RateLimiter
from gateway.providers.base import Pricing
from gateway.providers.echo import EchoProvider
from gateway.resilience import BreakerPolicy, BreakerRegistry, RetryPolicy
from gateway.routing import Route, Router, Strategy, Target
from gateway.types import ChatRequest, Message

KEY = "sk-gw-demo"


def banner(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m\n" + "-" * len(title))


def request(prompt: str, alias: str = "fast", **kwargs) -> ChatRequest:
    return ChatRequest(model=alias, messages=(Message("user", prompt),), **kwargs)


def build(**overrides) -> Engine:
    providers = overrides.pop(
        "providers",
        {
            "primary": EchoProvider(name="primary", pricing=Pricing(1.0, 2.0)),
            "backup": EchoProvider(name="backup", pricing=Pricing(0.2, 0.4)),
        },
    )
    routes = {
        "fast": Route(
            "fast",
            (
                Target("primary", "p-1", priority=0),
                Target("backup", "b-1", priority=1),
            ),
            overrides.pop("strategy", Strategy.PRIORITY),
        )
    }
    limiter = overrides.pop("limiter", RateLimiter())
    budgets = overrides.pop("budgets", BudgetLedger())
    return Engine(
        providers=providers,
        router=Router(routes),
        principals={KEY: Principal(key_id="demo")},
        limiter=limiter,
        budgets=budgets,
        cache=overrides.pop("cache", ResponseCache(enabled=False)),
        breakers=BreakerRegistry(overrides.pop("breaker", BreakerPolicy())),
        retry=overrides.pop(
            "retry", RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=False)
        ),
    )


async def demo_routing() -> None:
    banner("1. Routing: an alias resolves to a provider")
    engine = build()
    response = await engine.complete(request("Who serves this?"), api_key=KEY)
    print(f"  alias 'fast' -> {response.provider}/{response.model}")
    print(f"  tokens: {response.usage.total_tokens}, cost: ${response.cost_usd:.6f}")

    banner("2. Routing: 'cheapest' follows price, not declaration order")
    engine = build(strategy=Strategy.CHEAPEST)
    response = await engine.complete(request("Cheap please"), api_key=KEY)
    print(f"  primary is 5x the price of backup -> chose {response.provider}")


async def demo_retry_and_failover() -> None:
    banner("3. Retry inside one provider (2 transient faults, 3 attempts)")
    primary = EchoProvider(name="primary", fail_times=2)
    backup = EchoProvider(name="backup")
    engine = build(providers={"primary": primary, "backup": backup})
    response = await engine.complete(request("retry me"), api_key=KEY)
    print(f"  served by {response.provider} after {response.attempts} attempt(s)")
    print(f"  backup was never called: {backup.calls} call(s)")

    banner("4. Failover once a provider is exhausted")
    primary = EchoProvider(name="primary", always_fail=True)
    backup = EchoProvider(name="backup")
    engine = build(providers={"primary": primary, "backup": backup})
    response = await engine.complete(request("fail over"), api_key=KEY)
    print(f"  primary burned {primary.calls} attempts, then -> {response.provider}")

    banner("5. A permanent fault (400) is not retried")
    primary = EchoProvider(name="primary", always_fail=True, fault="bad_request")
    engine = build(providers={"primary": primary, "backup": EchoProvider(name="backup")})
    await engine.complete(request("bad request"), api_key=KEY)
    print(f"  primary called {primary.calls}x (not 3x) -- retrying a 400 is waste")

    banner("6. Every target down -> one error with per-provider detail")
    engine = build(
        providers={
            "primary": EchoProvider(name="primary", always_fail=True),
            "backup": EchoProvider(name="backup", always_fail=True, fault="timeout"),
        }
    )
    try:
        await engine.complete(request("nobody home"), api_key=KEY)
    except AllProvidersFailed as exc:
        for provider, reason in exc.failures.items():
            print(f"  {provider}: {reason}")


async def demo_circuit_breaker() -> None:
    banner("7. Circuit breaker: a dead provider stops costing latency")
    primary = EchoProvider(name="primary", always_fail=True)
    backup = EchoProvider(name="backup")
    engine = build(
        providers={"primary": primary, "backup": backup},
        breaker=BreakerPolicy(failure_threshold=2, reset_timeout_s=60.0),
        retry=RetryPolicy(max_attempts=2, base_delay_s=0.0, jitter=False),
    )
    await engine.complete(request("one"), api_key=KEY)
    state = engine.breakers.get("primary").state.value
    print(f"  after 2 failures the primary circuit is '{state}'")

    calls_before = primary.calls
    await engine.complete(request("two"), api_key=KEY)
    print(f"  next request skipped it entirely: {primary.calls - calls_before} new call(s)")
    print("  -> an outage becomes instant failover instead of slow failure")


async def demo_cache() -> None:
    banner("8. Cache: the same deterministic prompt is paid for once")
    primary = EchoProvider(name="primary")
    engine = build(
        providers={"primary": primary, "backup": EchoProvider(name="backup")},
        cache=ResponseCache(enabled=True, ttl_s=60),
    )
    first = await engine.complete(request("identical"), api_key=KEY)
    second = await engine.complete(request("identical"), api_key=KEY)
    print(f"  call 1: cached={first.cached}  cost=${first.cost_usd:.6f}")
    print(f"  call 2: cached={second.cached}  cost=${second.cost_usd:.6f}")
    print(f"  provider calls: {primary.calls}")

    sampled = await engine.complete(request("identical", temperature=0.9), api_key=KEY)
    print(f"  temperature=0.9 is never cached: cached={sampled.cached}")


async def demo_limits_and_budget() -> None:
    banner("9. Rate limit: refused before an upstream is touched")
    primary = EchoProvider(name="primary")
    limiter = RateLimiter()
    limiter.configure("demo", LimitSpec(rpm=2))
    engine = build(
        providers={"primary": primary, "backup": EchoProvider(name="backup")},
        limiter=limiter,
    )
    for i in range(1, 4):
        try:
            await engine.complete(request(f"call {i}"), api_key=KEY)
            print(f"  call {i}: ok")
        except RateLimited as exc:
            print(f"  call {i}: 429, retry after {exc.retry_after}s")
    print(f"  provider saw {primary.calls} call(s), not 3")

    banner("10. Budget: a hard cap refuses rather than overspending")
    expensive = EchoProvider(name="primary", pricing=Pricing(5000.0, 5000.0))
    budgets = BudgetLedger()
    budgets.configure("demo", BudgetSpec(hard_usd=0.001, window_s=3600))
    engine = build(
        providers={"primary": expensive, "backup": EchoProvider(name="backup")},
        budgets=budgets,
    )
    try:
        await engine.complete(request("spend it all"), api_key=KEY)
    except BudgetExceeded as exc:
        print(f"  402: {exc.message}")
    print(f"  provider saw {expensive.calls} call(s)")


async def demo_observability() -> None:
    banner("11. Observability")
    engine = build(cache=ResponseCache(enabled=True, ttl_s=60))
    for i in range(3):
        await engine.complete(request(f"q{i % 2}"), api_key=KEY)
    health = engine.health()
    print(f"  circuits:   {health['circuits']}")
    print(f"  cache:      {health['cache']}")
    print(f"  rate limit: {health['rate_limits'] or 'unlimited'}")
    print("\n  a few metric lines:")
    for line in engine.metrics.render().splitlines():
        if line.startswith(
            ("llm_gateway_requests_total{", "llm_gateway_tokens_total{")
        ):
            print(f"    {line}")


async def main() -> None:
    print("\033[1mllm-gateway — offline demo (no API keys, no network)\033[0m")
    await demo_routing()
    await demo_retry_and_failover()
    await demo_circuit_breaker()
    await demo_cache()
    await demo_limits_and_budget()
    await demo_observability()
    print("\n\033[1mdone.\033[0m All of the above ran against the real pipeline.\n")


if __name__ == "__main__":
    asyncio.run(main())
