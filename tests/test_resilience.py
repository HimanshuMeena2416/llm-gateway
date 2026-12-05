from __future__ import annotations

import random

from gateway.resilience import BreakerPolicy, CircuitBreaker, RetryPolicy, State

POLICY = BreakerPolicy(
    failure_threshold=3, success_threshold=2, reset_timeout_s=10.0, half_open_max_calls=2
)


def test_breaker_opens_after_threshold_failures():
    breaker = CircuitBreaker("p", POLICY)
    for _ in range(2):
        breaker.record_failure(now=0.0)
        assert breaker.state is State.CLOSED
    breaker.record_failure(now=0.0)
    assert breaker.state is State.OPEN
    assert breaker.allows(now=0.0) is False


def test_a_success_resets_the_failure_count_while_closed():
    breaker = CircuitBreaker("p", POLICY)
    breaker.record_failure(now=0.0)
    breaker.record_failure(now=0.0)
    breaker.record_success()
    breaker.record_failure(now=0.0)
    assert breaker.state is State.CLOSED


def test_breaker_moves_to_half_open_after_the_cooldown():
    breaker = CircuitBreaker("p", POLICY)
    for _ in range(3):
        breaker.record_failure(now=0.0)
    assert breaker.allows(now=9.0) is False
    assert breaker.allows(now=10.0) is True
    assert breaker.state is State.HALF_OPEN


def test_half_open_admits_only_a_bounded_number_of_probes():
    breaker = CircuitBreaker("p", POLICY)
    for _ in range(3):
        breaker.record_failure(now=0.0)
    assert breaker.allows(now=10.0) is True   # probe 1
    assert breaker.allows(now=10.0) is True   # probe 2
    assert breaker.allows(now=10.0) is False  # bounded


def test_enough_half_open_successes_close_the_breaker():
    breaker = CircuitBreaker("p", POLICY)
    for _ in range(3):
        breaker.record_failure(now=0.0)
    breaker.allows(now=10.0)
    breaker.record_success()
    breaker.record_success()
    assert breaker.state is State.CLOSED
    assert breaker.allows(now=10.0) is True


def test_one_half_open_failure_reopens_with_a_longer_cooldown():
    breaker = CircuitBreaker("p", POLICY)
    for _ in range(3):
        breaker.record_failure(now=0.0)
    assert breaker.consecutive_trips == 1
    breaker.allows(now=10.0)
    breaker.record_failure(now=10.0)
    assert breaker.state is State.OPEN
    assert breaker.consecutive_trips == 2
    # Second trip doubles the cooldown: still parked at +10s, open at +20s.
    assert breaker.allows(now=19.0) is False
    assert breaker.allows(now=30.0) is True


def test_cooldown_growth_is_capped():
    policy = BreakerPolicy(
        failure_threshold=1, reset_timeout_s=10.0, max_reset_timeout_s=25.0
    )
    breaker = CircuitBreaker("p", policy)
    for _ in range(8):
        breaker.record_failure(now=0.0)
    assert breaker._cooldown() == 25.0


def test_rejections_are_counted_for_observability():
    breaker = CircuitBreaker("p", POLICY)
    for _ in range(3):
        breaker.record_failure(now=0.0)
    breaker.allows(now=0.0)
    breaker.allows(now=1.0)
    assert breaker.snapshot()["rejections"] == 2


def test_retry_backoff_is_exponential_and_capped():
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=4.0, jitter=False)
    assert [policy.delay_for(i) for i in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 4.0]


def test_full_jitter_stays_within_the_bound():
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=8.0, jitter=True)
    rng = random.Random(7)
    for attempt in range(1, 6):
        ceiling = min(1.0 * 2 ** (attempt - 1), 8.0)
        delay = policy.delay_for(attempt, rng=rng)
        assert 0.0 <= delay <= ceiling
