"""HTTP surface.

The endpoint is deliberately OpenAI-shaped: any service already using an
OpenAI client points its ``base_url`` here and gains routing, failover, rate
limits, caching and cost accounting without a code change.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from gateway.config import Config, build_engine, load_engine
from gateway.engine import Engine, new_request_id
from gateway.errors import BadRequest, GatewayError, RateLimited
from gateway.types import ChatRequest

DEFAULT_CONFIG_PATH = os.environ.get("GATEWAY_CONFIG", "config.example.yaml")


def bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return request.headers.get("x-api-key") or None


def error_response(exc: GatewayError) -> JSONResponse:
    headers: dict[str, str] = {}
    if isinstance(exc, RateLimited):
        headers["retry-after"] = str(max(1, int(round(exc.retry_after))))
    return JSONResponse(exc.to_dict(), status_code=exc.status, headers=headers)


def create_app(engine: Engine | None = None, *, config_path: str | None = None) -> FastAPI:
    """Build the ASGI app.

    Passing an ``engine`` directly is how the tests run: no file, no env vars,
    no network.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.engine is None:
            app.state.engine = load_engine(config_path or DEFAULT_CONFIG_PATH)
        yield
        await app.state.engine.close()

    app = FastAPI(
        title="llm-gateway",
        version="0.1.0",
        summary="Routing, rate limiting, caching and failover in front of LLM providers.",
        lifespan=lifespan,
    )
    app.state.engine = engine

    def get_engine() -> Engine:
        if app.state.engine is None:  # pragma: no cover - lifespan sets this
            raise GatewayError("engine not initialised")
        return app.state.engine

    @app.exception_handler(GatewayError)
    async def _handle_gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return error_response(exc)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return get_engine().health()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> str:
        return get_engine().metrics.render()

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        eng = get_engine()
        return {
            "object": "list",
            "data": [
                {
                    "id": alias,
                    "object": "model",
                    "owned_by": "llm-gateway",
                    "targets": [
                        {"provider": t.provider, "model": t.model}
                        for t in eng.router.route(alias).targets  # type: ignore[union-attr]
                    ],
                    "strategy": eng.router.route(alias).strategy.value,  # type: ignore[union-attr]
                }
                for alias in eng.router.aliases
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        eng = get_engine()
        try:
            payload = await request.json()
        except Exception as exc:
            return error_response(BadRequest(f"body must be valid JSON: {exc}"))
        if not isinstance(payload, dict):
            return error_response(BadRequest("body must be a JSON object"))

        try:
            chat_request = ChatRequest.from_dict(payload)
        except ValueError as exc:
            return error_response(BadRequest(str(exc)))

        api_key = bearer_token(request)

        if chat_request.stream:
            return StreamingResponse(
                _sse(eng, chat_request, api_key),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            )

        try:
            response = await eng.complete(chat_request, api_key=api_key)
        except GatewayError as exc:
            return error_response(exc)
        return JSONResponse(response.to_openai_dict(new_request_id()))

    return app


async def _sse(
    engine: Engine, request: ChatRequest, api_key: str | None
) -> AsyncIterator[bytes]:
    """Server-sent events in the OpenAI delta format."""
    request_id = new_request_id()

    def frame(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": request_id,
            "object": "chat.completion.chunk",
            "model": request.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    try:
        yield frame(chunk({"role": "assistant", "content": ""}))
        async for piece in engine.stream(request, api_key=api_key):
            yield frame(chunk({"content": piece}))
        yield frame(chunk({}, "stop"))
    except GatewayError as exc:
        # The status line is long gone, so the error has to travel in-band.
        yield frame({"error": exc.to_dict()["error"]})
    yield b"data: [DONE]\n\n"


def app_from_dict(data: dict[str, Any]) -> FastAPI:
    """Convenience for tests and demos: build an app from an inline config."""
    return create_app(build_engine(Config.from_dict(data)))


__all__ = ["app_from_dict", "create_app"]
