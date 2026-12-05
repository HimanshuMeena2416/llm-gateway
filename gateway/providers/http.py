"""Shared HTTP machinery for real vendors.

Status-code classification lives here, in one place, because getting it wrong
is how a gateway turns a permanent 400 into twelve retries and a bill.
"""

from __future__ import annotations

import httpx

from gateway.errors import AuthError, BadRequest, ProviderError, ProviderTimeout, RateLimited
from gateway.providers.base import BaseProvider, Pricing

# 408 request timeout, 409 conflict, 429 throttle, 5xx: worth another attempt.
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class HTTPProvider(BaseProvider):
    """Base for vendors reached over HTTP."""

    base_url = ""

    def __init__(
        self,
        *,
        api_key: str,
        name: str | None = None,
        base_url: str | None = None,
        pricing: Pricing | None = None,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name=name, pricing=pricing)
        if not api_key:
            raise AuthError(f"{self.name}: missing API key")
        self.api_key = api_key
        self.base_url = (base_url or self.base_url).rstrip("/")
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def _post(self, path: str, payload: dict, headers: dict) -> dict:
        url = f"{self.base_url}{path}"
        try:
            response = await self.client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: {exc}", provider=self.name) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.name}: transport error: {exc}", provider=self.name
            ) from exc
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> dict:
        if response.status_code == 429:
            raise RateLimited(
                f"{self.name}: upstream rate limited",
                retry_after=_retry_after(response),
                provider=self.name,
            )
        if response.status_code in (401, 403):
            raise AuthError(f"{self.name}: upstream rejected the key", provider=self.name)
        if response.status_code == 400:
            raise BadRequest(f"{self.name}: {_snippet(response)}", provider=self.name)
        if response.status_code >= 400:
            raise ProviderError(
                f"{self.name}: HTTP {response.status_code}: {_snippet(response)}",
                provider=self.name,
                retryable=response.status_code in RETRYABLE_STATUS,
            )
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(
                f"{self.name}: malformed JSON body", provider=self.name
            ) from exc


def _retry_after(response: httpx.Response) -> float:
    raw = response.headers.get("retry-after")
    if not raw:
        return 1.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 1.0


def _snippet(response: httpx.Response, limit: int = 300) -> str:
    text = (response.text or "").strip().replace("\n", " ")
    return text[:limit]


__all__ = ["HTTPProvider", "RETRYABLE_STATUS"]
