from __future__ import annotations

import pytest

from gateway.budget import BudgetLedger, BudgetSpec
from gateway.cache import ResponseCache
from gateway.types import ChatResponse, Usage
from tests.conftest import make_request


def response_for(text: str = "hi") -> ChatResponse:
    return ChatResponse(
        text=text,
        model="m",
        provider="p",
        usage=Usage(10, 5),
        cost_usd=0.002,
    )


def test_identical_requests_share_a_cache_key():
    assert make_request("a").cache_key() == make_request("a").cache_key()
    assert make_request("a").cache_key() != make_request("b").cache_key()


def test_streaming_does_not_change_the_cache_key():
    assert make_request("a", stream=True).cache_key() == make_request("a").cache_key()


def test_cache_returns_a_hit_marked_free_and_instant():
    cache = ResponseCache(ttl_s=10)
    request = make_request()
    cache.put(request, response_for(), now=0.0)
    hit = cache.get(request, now=1.0)
    assert hit is not None
    assert hit.cached is True
    assert hit.cost_usd == 0.0
    assert hit.attempts == 0
    assert hit.text == "hi"


def test_entries_expire_after_the_ttl():
    cache = ResponseCache(ttl_s=5)
    request = make_request()
    cache.put(request, response_for(), now=0.0)
    assert cache.get(request, now=5.1) is None
    assert cache.stats.expirations == 1


def test_sampling_requests_are_never_cached():
    cache = ResponseCache(ttl_s=10, max_temperature=0.0)
    request = make_request(temperature=0.7)
    cache.put(request, response_for())
    assert cache.get(request) is None
    assert len(cache) == 0


def test_lru_eviction_keeps_the_most_recently_used():
    cache = ResponseCache(max_entries=2, ttl_s=100)
    a, b, c = make_request("a"), make_request("b"), make_request("c")
    cache.put(a, response_for("a"), now=0.0)
    cache.put(b, response_for("b"), now=0.0)
    cache.get(a, now=0.0)                      # a becomes most recent
    cache.put(c, response_for("c"), now=0.0)   # evicts b
    assert cache.get(a, now=0.0) is not None
    assert cache.get(b, now=0.0) is None
    assert cache.stats.evictions == 1


def test_hit_rate_is_reported():
    cache = ResponseCache(ttl_s=10)
    request = make_request()
    cache.get(request)                  # miss
    cache.put(request, response_for())
    cache.get(request)                  # hit
    assert cache.stats.as_dict()["hit_rate"] == pytest.approx(0.5)


def test_hard_budget_blocks_the_call_before_it_is_made():
    ledger = BudgetLedger()
    ledger.configure("k", BudgetSpec(hard_usd=1.0, window_s=3600))
    ledger.record("k", 0.95, now=1000.0)
    allowed, reason = ledger.check("k", projected_usd=0.10, now=1000.0)
    assert allowed is False
    assert "hard budget" in reason


def test_spend_leaves_the_rolling_window():
    ledger = BudgetLedger()
    ledger.configure("k", BudgetSpec(hard_usd=1.0, window_s=60))
    ledger.record("k", 0.99, now=1000.0)
    assert ledger.check("k", 0.5, now=1030.0)[0] is False
    assert ledger.check("k", 0.5, now=1061.0)[0] is True


def test_soft_limit_warns_without_blocking():
    ledger = BudgetLedger()
    ledger.configure("k", BudgetSpec(soft_usd=0.5, hard_usd=10.0))
    ledger.record("k", 0.6)
    state = ledger.state("k")
    assert state.over_soft is True
    assert ledger.check("k", 0.1)[0] is True


def test_unconfigured_keys_have_no_cap():
    ledger = BudgetLedger()
    ledger.record("k", 10_000.0)
    assert ledger.check("k", 10_000.0)[0] is True
    assert ledger.state("k").remaining_usd == float("inf")
