from __future__ import annotations

import pytest

from gateway.errors import ConfigError
from gateway.routing import LatencyTracker, Route, Router, Strategy, Target

A = Target("alpha", "m1", priority=1, weight=3)
B = Target("beta", "m2", priority=0, weight=1)
C = Target("gamma", "m3", priority=2, weight=0)


def router_for(strategy: Strategy, targets=(A, B, C)) -> Router:
    return Router({"x": Route("x", tuple(targets), strategy)})


def test_priority_strategy_respects_declared_order():
    router = router_for(Strategy.PRIORITY)
    order = router.order(router.route("x"))
    assert [t.provider for t in order] == ["beta", "alpha", "gamma"]


def test_cheapest_strategy_sorts_by_projected_cost():
    router = router_for(Strategy.CHEAPEST)
    costs = {"alpha": 0.9, "beta": 2.0, "gamma": 0.1}
    order = router.order(router.route("x"), cost_of=costs)
    assert [t.provider for t in order] == ["gamma", "alpha", "beta"]


def test_lowest_latency_strategy_follows_observed_latency():
    tracker = LatencyTracker()
    tracker.observe("alpha", 500)
    tracker.observe("beta", 900)
    tracker.observe("gamma", 120)
    router = Router({"x": Route("x", (A, B, C), Strategy.LOWEST_LATENCY)}, latency=tracker)
    order = router.order(router.route("x"))
    assert [t.provider for t in order] == ["gamma", "alpha", "beta"]


def test_every_strategy_returns_a_full_failover_chain():
    """Ordering must never drop a target: a pricey provider beats no answer."""
    for strategy in Strategy:
        router = router_for(strategy)
        order = router.order(router.route("x"), cost_of={"alpha": 1, "beta": 2, "gamma": 3})
        assert sorted(t.provider for t in order) == ["alpha", "beta", "gamma"]


def test_round_robin_rotates_the_head():
    router = router_for(Strategy.ROUND_ROBIN)
    route = router.route("x")
    heads = [router.order(route)[0].provider for _ in range(4)]
    assert heads == ["alpha", "beta", "gamma", "alpha"]


def test_weighted_split_is_deterministic_and_roughly_proportional():
    router = router_for(Strategy.WEIGHTED, targets=(A, B))  # weights 3 and 1
    route = router.route("x")
    heads = [router.order(route)[0].provider for _ in range(100)]
    assert heads.count("alpha") == 75
    assert heads.count("beta") == 25
    # Determinism: a fresh router with the same inputs makes the same choices.
    again = router_for(Strategy.WEIGHTED, targets=(A, B))
    assert [again.order(again.route("x"))[0].provider for _ in range(100)] == heads


def test_latency_tracker_is_an_ewma_weighted_to_recent_samples():
    tracker = LatencyTracker(alpha=0.5)
    tracker.observe("p", 100)
    tracker.observe("p", 200)
    assert tracker.get("p") == pytest.approx(150.0)
    tracker.observe("p", 200)
    assert tracker.get("p") == pytest.approx(175.0)


def test_unmeasured_providers_sort_first_so_they_get_a_chance():
    tracker = LatencyTracker()
    tracker.observe("alpha", 50)
    router = Router({"x": Route("x", (A, B), Strategy.LOWEST_LATENCY)}, latency=tracker)
    assert router.order(router.route("x"))[0].provider == "beta"


def test_a_route_with_no_targets_is_a_config_error():
    with pytest.raises(ConfigError):
        Route("x", ())
