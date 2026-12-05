from __future__ import annotations

import pytest

from gateway.limits import LimitSpec, RateLimiter, TokenBucket


def test_bucket_starts_full_and_drains():
    bucket = TokenBucket(10, 1, now=0.0)
    assert bucket.try_consume(10, now=0.0)
    assert not bucket.try_consume(1, now=0.0)


def test_bucket_refills_continuously_not_on_a_window_boundary():
    bucket = TokenBucket(60, 1, now=0.0)
    assert bucket.try_consume(60, now=0.0)
    # Half a second in, half a token is available -- no cliff at t=60.
    assert not bucket.try_consume(1, now=0.5)
    assert bucket.try_consume(1, now=1.0)


def test_bucket_never_exceeds_capacity():
    bucket = TokenBucket(5, 100, now=0.0)
    bucket.try_consume(5, now=0.0)
    assert bucket.try_consume(5, now=10_000.0)
    assert not bucket.try_consume(1, now=10_000.0)


def test_retry_after_reports_the_real_wait():
    bucket = TokenBucket(10, 2, now=0.0)
    bucket.try_consume(10, now=0.0)
    assert bucket.retry_after(4, now=0.0) == pytest.approx(2.0)


def test_charge_lets_the_bucket_go_into_debt():
    bucket = TokenBucket(10, 1, now=0.0)
    bucket.charge(25, now=0.0)
    assert bucket.tokens == pytest.approx(-15.0)


@pytest.mark.asyncio
async def test_rpm_limit_rejects_and_reports_retry_after():
    limiter = RateLimiter()
    limiter.configure("k", LimitSpec(rpm=2))
    assert (await limiter.acquire("k", 10))[0] is True
    assert (await limiter.acquire("k", 10))[0] is True
    allowed, retry_after = await limiter.acquire("k", 10)
    assert allowed is False
    assert retry_after > 0


@pytest.mark.asyncio
async def test_tpm_limit_rejects_large_requests():
    limiter = RateLimiter()
    limiter.configure("k", LimitSpec(tpm=100))
    assert (await limiter.acquire("k", 100))[0] is True
    assert (await limiter.acquire("k", 1))[0] is False


@pytest.mark.asyncio
async def test_token_rejection_refunds_the_request_unit():
    """A caller refused on tokens must not also lose a request slot."""
    limiter = RateLimiter()
    limiter.configure("k", LimitSpec(rpm=1, tpm=10))
    allowed, _ = await limiter.acquire("k", 50)
    assert allowed is False
    # The single rpm slot survived, so a small request still gets through.
    assert (await limiter.acquire("k", 5))[0] is True


@pytest.mark.asyncio
async def test_reconcile_charges_actual_overage():
    limiter = RateLimiter()
    limiter.configure("k", LimitSpec(tpm=1000))
    await limiter.acquire("k", 100)
    await limiter.reconcile("k", 100, 900)
    # 1000 - 100 - 800 = 100 left.
    assert (await limiter.acquire("k", 150))[0] is False


@pytest.mark.asyncio
async def test_unconfigured_keys_are_unlimited():
    limiter = RateLimiter()
    for _ in range(50):
        assert (await limiter.acquire("anything", 10_000))[0] is True


def test_invalid_bucket_configuration_is_rejected():
    with pytest.raises(ValueError):
        TokenBucket(0, 1)
    with pytest.raises(ValueError):
        TokenBucket(1, 0)
