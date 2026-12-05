"""HTTP-surface tests: the gateway must look like OpenAI to its callers."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.engine import Principal
from gateway.limits import LimitSpec, RateLimiter
from gateway.providers.echo import EchoProvider
from tests.conftest import make_engine


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(make_engine()))


def body(prompt: str = "hello", **kwargs) -> dict:
    payload = {"model": "fast", "messages": [{"role": "user", "content": prompt}]}
    payload.update(kwargs)
    return payload


def test_chat_completion_matches_the_openai_response_shape(client: TestClient):
    response = client.post("/v1/chat/completions", json=body("hi there"))
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert "hi there" in data["choices"][0]["message"]["content"]
    assert set(data["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}


def test_gateway_decisions_are_exposed_for_debugging(client: TestClient):
    data = client.post("/v1/chat/completions", json=body()).json()
    meta = data["x_gateway"]
    assert meta["provider"] == "primary"
    assert meta["cached"] is False
    assert meta["attempts"] == 1


def test_malformed_bodies_get_a_400_not_a_500(client: TestClient):
    assert client.post("/v1/chat/completions", content=b"not json").status_code == 400
    assert client.post("/v1/chat/completions", json={"model": "fast"}).status_code == 400
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 400
    bad_role = {"model": "fast", "messages": [{"role": "wizard", "content": "x"}]}
    assert client.post("/v1/chat/completions", json=bad_role).status_code == 400


def test_unknown_alias_returns_404(client: TestClient):
    response = client.post("/v1/chat/completions", json=body(model="missing"))
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "model_not_found"


def test_rate_limited_requests_return_429_with_retry_after():
    limiter = RateLimiter()
    limiter.configure("team", LimitSpec(rpm=1))
    engine = make_engine(
        principals={"secret": Principal(key_id="team")}, limiter=limiter
    )
    client = TestClient(create_app(engine))
    headers = {"Authorization": "Bearer secret"}
    assert client.post("/v1/chat/completions", json=body(), headers=headers).status_code == 200
    second = client.post("/v1/chat/completions", json=body("x"), headers=headers)
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) >= 1


def test_missing_credentials_return_401():
    engine = make_engine(principals={"secret": Principal(key_id="team")})
    client = TestClient(create_app(engine))
    assert client.post("/v1/chat/completions", json=body()).status_code == 401


def test_all_providers_down_returns_502_with_the_failure_map():
    engine = make_engine(
        providers={
            "primary": EchoProvider(name="primary", always_fail=True),
            "secondary": EchoProvider(name="secondary", always_fail=True),
        }
    )
    client = TestClient(create_app(engine))
    response = client.post("/v1/chat/completions", json=body())
    assert response.status_code == 502
    assert set(response.json()["error"]["failures"]) == {"primary", "secondary"}


def test_streaming_emits_openai_style_sse_frames(client: TestClient):
    with client.stream("POST", "/v1/chat/completions", json=body("abc", stream=True)) as r:
        assert r.status_code == 200
        frames = [
            json.loads(line[6:])
            for line in r.iter_lines()
            if line.startswith("data: ") and not line.endswith("[DONE]")
        ]
    assert frames[0]["choices"][0]["delta"]["role"] == "assistant"
    assert frames[-1]["choices"][0]["finish_reason"] == "stop"
    text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
    assert "abc" in text


def test_models_endpoint_describes_aliases_and_targets(client: TestClient):
    data = client.get("/v1/models").json()
    entry = data["data"][0]
    assert entry["id"] == "fast"
    assert entry["strategy"] == "priority"
    assert {t["provider"] for t in entry["targets"]} == {"primary", "secondary"}


def test_healthz_and_metrics_are_exposed(client: TestClient):
    client.post("/v1/chat/completions", json=body())
    assert client.get("/healthz").json()["status"] == "ok"
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "llm_gateway_requests_total" in metrics.text
    assert metrics.headers["content-type"].startswith("text/plain")
