"""The request pipeline.

Order matters, and it is the cheap-rejection-first order:

1. **Auth** — resolve the API key to a principal.
2. **Route** — resolve the model alias to candidate targets.
3. **Cache** — a hit skips everything below it.
4. **Rate limit** — reject before spending money.
5. **Budget** — reject before spending money.
6. **Attempt loop** — for each candidate target: check its breaker, call it,
   retry *within* a provider on transient faults, then **fail over** to the
   next provider when that provider is exhausted.
7. **Record** — usage, cost, latency, breaker state, metrics.

Steps 4 and 5 sit above the attempt loop on purpose: a throttled or
over-budget caller should never reach an upstream at all.
"""

from __future__ import annotations

import random
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from gateway.budget import BudgetLedger
from gateway.cache import ResponseCache
from gateway.errors import (
    AllProvidersFailed,
    AuthError,
    BudgetExceeded,
    GatewayError,
    NoRouteError,
    ProviderError,
    RateLimited,
)
from gateway.limits import RateLimiter
from gateway.metrics import Metrics
from gateway.resilience import BreakerRegistry, RetryPolicy, State, sleep
from gateway.routing import Router, Target
from gateway.types import ChatRequest, ChatResponse, estimate_request_tokens

_STATE_VALUE = {State.CLOSED: 0.0, State.HALF_OPEN: 1.0, State.OPEN: 2.0}


@dataclass(frozen=True, slots=True)
class Principal:
    """An authenticated caller."""

    key_id: str
    allowed_aliases: frozenset[str] = frozenset()

    def may_use(self, alias: str) -> bool:
        return not self.allowed_aliases or alias in self.allowed_aliases


@dataclass(slots=True)
class AttemptRecord:
    provider: str
    model: str
    ok: bool
    error: str | None
    latency_ms: float


class Engine:
    """Stateful, long-lived. One instance per process."""

    def __init__(
        self,
        *,
        providers: dict[str, object],
        router: Router,
        principals: dict[str, Principal],
        limiter: RateLimiter | None = None,
        budgets: BudgetLedger | None = None,
        cache: ResponseCache | None = None,
        breakers: BreakerRegistry | None = None,
        retry: RetryPolicy | None = None,
        metrics: Metrics | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.providers = providers
        self.router = router
        self.principals = principals
        self.limiter = RateLimiter() if limiter is None else limiter
        self.budgets = BudgetLedger() if budgets is None else budgets
        # `cache or ResponseCache()` would be a bug: ResponseCache defines
        # __len__, so an empty (and therefore falsy) configured cache would be
        # thrown away and replaced by a default one.
        self.cache = ResponseCache() if cache is None else cache
        self.breakers = BreakerRegistry() if breakers is None else breakers
        self.retry = RetryPolicy() if retry is None else retry
        self.metrics = Metrics() if metrics is None else metrics
        self._rng = rng or random.Random(0xA17EA)
        self._inflight = 0

    # ---------------------------------------------------------------- auth

    def authenticate(self, api_key: str | None) -> Principal:
        if not self.principals:
            # No keys configured: open mode, useful for local development.
            return Principal(key_id="anonymous")
        if not api_key:
            raise AuthError("missing API key: send 'Authorization: Bearer <key>'")
        principal = self.principals.get(api_key)
        if principal is None:
            raise AuthError("unknown API key")
        return principal

    # ------------------------------------------------------------- helpers

    def _projected_cost(self, target: Target, estimated_tokens: int) -> float:
        provider = self.providers.get(target.provider)
        pricing = getattr(provider, "pricing", None)
        if pricing is None:
            return 0.0
        # Assume the completion is a quarter of the prompt for projection.
        return pricing.cost(estimated_tokens, max(1, estimated_tokens // 4))

    def _cost_table(self, estimated_tokens: int) -> dict[str, float]:
        table: dict[str, float] = {}
        for name, provider in self.providers.items():
            pricing = getattr(provider, "pricing", None)
            table[name] = (
                pricing.cost(estimated_tokens, max(1, estimated_tokens // 4))
                if pricing
                else 0.0
            )
        return table

    def _sync_breaker_gauges(self) -> None:
        for name in self.providers:
            breaker = self.breakers.get(name)
            self.metrics.breaker_state.set(
                _STATE_VALUE[breaker.state], provider=name
            )

    # ---------------------------------------------------------------- main

    async def complete(
        self, request: ChatRequest, *, api_key: str | None = None
    ) -> ChatResponse:
        started = time.perf_counter()
        self._inflight += 1
        self.metrics.inflight.set(float(self._inflight))
        try:
            return await self._complete(request, api_key, started)
        finally:
            self._inflight -= 1
            self.metrics.inflight.set(float(self._inflight))
            self._sync_breaker_gauges()

    async def _complete(
        self, request: ChatRequest, api_key: str | None, started: float
    ) -> ChatResponse:
        principal = self.authenticate(api_key)

        route = self.router.route(request.model)
        if route is None:
            raise NoRouteError(
                f"unknown model alias {request.model!r}; "
                f"available: {', '.join(self.router.aliases) or 'none'}"
            )
        if not principal.may_use(request.model):
            raise AuthError(f"key {principal.key_id!r} may not use alias {request.model!r}")

        # 3. Cache ---------------------------------------------------------
        cached = self.cache.get(request)
        if cached is not None:
            self.metrics.cache_events.inc(result="hit", alias=request.model)
            self.metrics.requests.inc(
                alias=request.model, provider=cached.provider, outcome="cache_hit"
            )
            cached.latency_ms = (time.perf_counter() - started) * 1000
            self.metrics.latency.observe(cached.latency_ms / 1000, alias=request.model)
            return cached
        if self.cache.cacheable(request):
            self.metrics.cache_events.inc(result="miss", alias=request.model)

        estimated = estimate_request_tokens(request) + request.max_tokens

        # 4. Rate limit ----------------------------------------------------
        allowed, retry_after = await self.limiter.acquire(principal.key_id, estimated)
        if not allowed:
            self.metrics.requests.inc(
                alias=request.model, provider="none", outcome="rate_limited"
            )
            raise RateLimited(
                f"rate limit exceeded for key {principal.key_id!r}",
                retry_after=retry_after,
            )

        # 5. Budget --------------------------------------------------------
        ordered = self.router.order(route, cost_of=self._cost_table(estimated))
        projected = self._projected_cost(ordered[0], estimated)
        ok, reason = self.budgets.check(principal.key_id, projected)
        if not ok:
            self.metrics.requests.inc(
                alias=request.model, provider="none", outcome="budget_exceeded"
            )
            raise BudgetExceeded(reason)

        # 6. Attempt loop --------------------------------------------------
        failures: dict[str, str] = {}
        attempts: list[AttemptRecord] = []

        for target in ordered:
            provider = self.providers.get(target.provider)
            if provider is None:
                failures[target.provider] = "provider not configured"
                continue

            breaker = self.breakers.get(target.provider)
            if not breaker.allows():
                failures[target.provider] = f"circuit {breaker.state.value}"
                self.metrics.attempts.inc(
                    provider=target.provider, outcome="circuit_open"
                )
                continue

            response, error = await self._attempt_provider(
                provider, request, target, attempts
            )
            if response is not None:
                total_ms = (time.perf_counter() - started) * 1000
                response.latency_ms = total_ms
                response.attempts = len(attempts)
                self.router.latency.observe(target.provider, total_ms)
                self.cache.put(request, response)
                self.budgets.record(principal.key_id, response.cost_usd)
                await self.limiter.reconcile(
                    principal.key_id, estimated, response.usage.total_tokens
                )
                self.metrics.tokens.inc(
                    response.usage.prompt_tokens, provider=target.provider, kind="prompt"
                )
                self.metrics.tokens.inc(
                    response.usage.completion_tokens,
                    provider=target.provider,
                    kind="completion",
                )
                self.metrics.cost.inc(response.cost_usd, provider=target.provider)
                self.metrics.requests.inc(
                    alias=request.model, provider=target.provider, outcome="success"
                )
                self.metrics.latency.observe(total_ms / 1000, alias=request.model)
                return response

            failures[target.provider] = error or "unknown error"

        # Everything is exhausted.
        self.metrics.requests.inc(alias=request.model, provider="none", outcome="failed")
        self.metrics.latency.observe(
            (time.perf_counter() - started) / 1000, alias=request.model
        )
        raise AllProvidersFailed(
            f"all {len(ordered)} target(s) for alias {request.model!r} failed", failures
        )

    async def _attempt_provider(
        self,
        provider: object,
        request: ChatRequest,
        target: Target,
        attempts: list[AttemptRecord],
    ) -> tuple[ChatResponse | None, str | None]:
        """Retry within one provider. Returns ``(response, error)``."""
        breaker = self.breakers.get(target.provider)
        last_error: str | None = None

        for attempt in range(1, self.retry.max_attempts + 1):
            call_started = time.perf_counter()
            try:
                response = await provider.chat(request, target.model)  # type: ignore[attr-defined]
            except GatewayError as exc:
                latency_ms = (time.perf_counter() - call_started) * 1000
                attempts.append(
                    AttemptRecord(target.provider, target.model, False, str(exc), latency_ms)
                )
                self.metrics.attempts.inc(provider=target.provider, outcome=exc.code)
                self.metrics.upstream_latency.observe(
                    latency_ms / 1000, provider=target.provider
                )
                last_error = str(exc)
                breaker.record_failure()

                if not exc.retryable or attempt == self.retry.max_attempts:
                    return None, last_error

                delay = (
                    exc.retry_after
                    if isinstance(exc, RateLimited)
                    else self.retry.delay_for(attempt, rng=self._rng)
                )
                await sleep(delay)
                if not breaker.allows():
                    return None, f"circuit opened after {attempt} attempt(s): {last_error}"
                continue
            except Exception as exc:  # pragma: no cover - defensive
                latency_ms = (time.perf_counter() - call_started) * 1000
                attempts.append(
                    AttemptRecord(target.provider, target.model, False, repr(exc), latency_ms)
                )
                self.metrics.attempts.inc(provider=target.provider, outcome="unhandled")
                breaker.record_failure()
                return None, f"unhandled provider error: {exc!r}"

            latency_ms = (time.perf_counter() - call_started) * 1000
            attempts.append(
                AttemptRecord(target.provider, target.model, True, None, latency_ms)
            )
            self.metrics.attempts.inc(provider=target.provider, outcome="success")
            self.metrics.upstream_latency.observe(
                latency_ms / 1000, provider=target.provider
            )
            breaker.record_success()
            return response, None

        return None, last_error  # pragma: no cover - loop always returns

    # -------------------------------------------------------------- stream

    async def stream(
        self, request: ChatRequest, *, api_key: str | None = None
    ) -> AsyncIterator[str]:
        """Streaming path.

        Failover before the first byte only. Once tokens have reached the
        client, silently switching provider mid-response would splice two
        different completions together, so a mid-stream break is surfaced as
        an error rather than papered over.
        """
        principal = self.authenticate(api_key)
        route = self.router.route(request.model)
        if route is None:
            raise NoRouteError(f"unknown model alias {request.model!r}")
        if not principal.may_use(request.model):
            raise AuthError(f"key {principal.key_id!r} may not use alias {request.model!r}")

        estimated = estimate_request_tokens(request) + request.max_tokens
        allowed, retry_after = await self.limiter.acquire(principal.key_id, estimated)
        if not allowed:
            raise RateLimited("rate limit exceeded", retry_after=retry_after)

        ok, reason = self.budgets.check(principal.key_id)
        if not ok:
            raise BudgetExceeded(reason)

        failures: dict[str, str] = {}
        for target in self.router.order(route, cost_of=self._cost_table(estimated)):
            provider = self.providers.get(target.provider)
            if provider is None:
                failures[target.provider] = "provider not configured"
                continue
            breaker = self.breakers.get(target.provider)
            if not breaker.allows():
                failures[target.provider] = f"circuit {breaker.state.value}"
                continue

            emitted = False
            try:
                async for chunk in provider.stream(request, target.model):  # type: ignore[attr-defined]
                    emitted = True
                    yield chunk
            except GatewayError as exc:
                breaker.record_failure()
                failures[target.provider] = str(exc)
                if emitted:
                    raise ProviderError(
                        f"{target.provider} failed mid-stream after emitting tokens: {exc}",
                        provider=target.provider,
                        retryable=False,
                    ) from exc
                continue

            breaker.record_success()
            self.metrics.requests.inc(
                alias=request.model, provider=target.provider, outcome="success_stream"
            )
            return

        raise AllProvidersFailed(
            f"all targets for alias {request.model!r} failed", failures
        )

    # ---------------------------------------------------------------- misc

    def health(self) -> dict[str, object]:
        self._sync_breaker_gauges()
        return {
            "status": "ok",
            "providers": sorted(self.providers),
            "aliases": self.router.aliases,
            "circuits": self.breakers.snapshot(),
            "cache": self.cache.stats.as_dict(),
            "latency_ewma_ms": self.router.latency.snapshot(),
            "rate_limits": self.limiter.snapshot(),
            "budgets": self.budgets.snapshot(),
            "inflight": self._inflight,
        }

    async def close(self) -> None:
        for provider in self.providers.values():
            closer = getattr(provider, "close", None)
            if closer is not None:
                await closer()


def new_request_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


__all__ = ["AttemptRecord", "Engine", "Principal", "new_request_id"]
