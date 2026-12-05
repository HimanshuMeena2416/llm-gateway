"""Error taxonomy.

The distinction that matters to the gateway is not *which* vendor failed but
whether the failure is worth retrying, worth failing over, or final.
"""

from __future__ import annotations


class GatewayError(Exception):
    """Base class. ``status`` is the HTTP code surfaced to the caller."""

    status = 500
    code = "gateway_error"
    retryable = False

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider

    def to_dict(self) -> dict[str, object]:
        body: dict[str, object] = {"message": self.message, "type": self.code}
        if self.provider:
            body["provider"] = self.provider
        return {"error": body}


class ConfigError(GatewayError):
    status = 500
    code = "config_error"


class BadRequest(GatewayError):
    status = 400
    code = "invalid_request_error"


class AuthError(GatewayError):
    status = 401
    code = "authentication_error"


class NoRouteError(GatewayError):
    """The alias resolved to nothing usable."""

    status = 404
    code = "model_not_found"


class RateLimited(GatewayError):
    status = 429
    code = "rate_limit_exceeded"
    retryable = True

    def __init__(
        self, message: str, *, retry_after: float = 1.0, provider: str | None = None
    ) -> None:
        super().__init__(message, provider=provider)
        self.retry_after = retry_after


class BudgetExceeded(GatewayError):
    """Spend cap hit. Not retryable: more attempts cost more money."""

    status = 402
    code = "budget_exceeded"


class ProviderError(GatewayError):
    """Upstream returned something we could not use."""

    status = 502
    code = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        retryable: bool = True,
        status: int | None = None,
    ) -> None:
        super().__init__(message, provider=provider)
        self.retryable = retryable
        if status is not None:
            self.status = status


class ProviderTimeout(ProviderError):
    code = "provider_timeout"

    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(message, provider=provider, retryable=True, status=504)


class CircuitOpen(GatewayError):
    """A provider is parked; skip it without spending a request."""

    status = 503
    code = "circuit_open"
    retryable = True


class AllProvidersFailed(GatewayError):
    status = 502
    code = "all_providers_failed"

    def __init__(self, message: str, failures: dict[str, str]) -> None:
        super().__init__(message)
        self.failures = failures

    def to_dict(self) -> dict[str, object]:
        body = super().to_dict()
        body["error"]["failures"] = self.failures  # type: ignore[index]
        return body


__all__ = [
    "AllProvidersFailed",
    "AuthError",
    "BadRequest",
    "BudgetExceeded",
    "CircuitOpen",
    "ConfigError",
    "GatewayError",
    "NoRouteError",
    "ProviderError",
    "ProviderTimeout",
    "RateLimited",
]
