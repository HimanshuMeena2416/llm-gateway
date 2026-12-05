"""YAML configuration: parse, validate, and build an :class:`Engine`.

Secrets are never written in the config file. ``api_key_env`` names an
environment variable; the loader reads it at startup and fails fast if it is
missing, so a misconfigured deploy dies at boot instead of at 3am under load.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gateway.budget import BudgetLedger, BudgetSpec
from gateway.cache import ResponseCache
from gateway.engine import Engine, Principal
from gateway.errors import ConfigError
from gateway.limits import LimitSpec, RateLimiter
from gateway.metrics import Metrics
from gateway.providers import REGISTRY
from gateway.providers.base import Pricing
from gateway.resilience import BreakerPolicy, BreakerRegistry, RetryPolicy
from gateway.routing import Route, Router, Strategy, Target


@dataclass(slots=True)
class Config:
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> Config:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {p}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{p}: top level must be a mapping")
        return cls(raw=data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return cls(raw=dict(data))


def _require(d: dict[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ConfigError(f"{where}: missing required field {key!r}")
    return d[key]


def build_providers(config: Config) -> dict[str, Any]:
    section = config.raw.get("providers") or {}
    if not isinstance(section, dict) or not section:
        raise ConfigError("config: 'providers' must be a non-empty mapping")

    providers: dict[str, Any] = {}
    for name, spec in section.items():
        if not isinstance(spec, dict):
            raise ConfigError(f"provider {name!r}: must be a mapping")
        kind = _require(spec, "kind", f"provider {name!r}")
        cls = REGISTRY.get(kind)
        if cls is None:
            raise ConfigError(
                f"provider {name!r}: unknown kind {kind!r}; "
                f"known kinds: {', '.join(sorted(REGISTRY))}"
            )

        kwargs: dict[str, Any] = {"name": name}
        if (pricing := spec.get("pricing")) is not None:
            if not isinstance(pricing, dict):
                raise ConfigError(f"provider {name!r}: 'pricing' must be a mapping")
            kwargs["pricing"] = Pricing(
                prompt_per_mtok=float(pricing.get("prompt_per_mtok", 0.0)),
                completion_per_mtok=float(pricing.get("completion_per_mtok", 0.0)),
            )

        if kind == "echo":
            for key in ("fail_times", "always_fail", "fault", "latency_s", "reply"):
                if key in spec:
                    kwargs[key] = spec[key]
        else:
            env = spec.get("api_key_env")
            if not env:
                raise ConfigError(
                    f"provider {name!r}: 'api_key_env' is required for kind {kind!r}"
                )
            api_key = os.environ.get(str(env), "")
            if not api_key:
                raise ConfigError(
                    f"provider {name!r}: environment variable {env!r} is unset or empty"
                )
            kwargs["api_key"] = api_key
            if spec.get("base_url"):
                kwargs["base_url"] = spec["base_url"]
            if spec.get("timeout_s") is not None:
                kwargs["timeout_s"] = float(spec["timeout_s"])

        providers[name] = cls(**kwargs)
    return providers


def build_router(config: Config, providers: dict[str, Any]) -> Router:
    section = config.raw.get("routes") or {}
    if not isinstance(section, dict) or not section:
        raise ConfigError("config: 'routes' must be a non-empty mapping")

    routes: dict[str, Route] = {}
    for alias, spec in section.items():
        if not isinstance(spec, dict):
            raise ConfigError(f"route {alias!r}: must be a mapping")
        raw_targets = _require(spec, "targets", f"route {alias!r}")
        if not isinstance(raw_targets, list) or not raw_targets:
            raise ConfigError(f"route {alias!r}: 'targets' must be a non-empty list")

        targets = []
        for index, item in enumerate(raw_targets):
            if not isinstance(item, dict):
                raise ConfigError(f"route {alias!r} target #{index}: must be a mapping")
            provider = _require(item, "provider", f"route {alias!r} target #{index}")
            if provider not in providers:
                raise ConfigError(
                    f"route {alias!r} target #{index}: unknown provider {provider!r}"
                )
            targets.append(
                Target(
                    provider=str(provider),
                    model=str(_require(item, "model", f"route {alias!r} target #{index}")),
                    weight=float(item.get("weight", 1.0)),
                    priority=int(item.get("priority", index)),
                )
            )

        raw_strategy = str(spec.get("strategy", "priority"))
        try:
            strategy = Strategy(raw_strategy)
        except ValueError as exc:
            raise ConfigError(
                f"route {alias!r}: unknown strategy {raw_strategy!r}; "
                f"known: {', '.join(s.value for s in Strategy)}"
            ) from exc

        routes[alias] = Route(alias=alias, targets=tuple(targets), strategy=strategy)

    return Router(routes)


def build_principals(
    config: Config, limiter: RateLimiter, budgets: BudgetLedger
) -> dict[str, Principal]:
    section = config.raw.get("api_keys") or []
    if not isinstance(section, list):
        raise ConfigError("config: 'api_keys' must be a list")

    principals: dict[str, Principal] = {}
    for index, spec in enumerate(section):
        if not isinstance(spec, dict):
            raise ConfigError(f"api_keys[{index}]: must be a mapping")
        key_id = str(_require(spec, "id", f"api_keys[{index}]"))
        env = _require(spec, "key_env", f"api_keys[{index}]")
        secret = os.environ.get(str(env), "")
        if not secret:
            raise ConfigError(
                f"api_keys[{index}] ({key_id}): environment variable {env!r} is unset"
            )
        if secret in principals:
            raise ConfigError(f"api_keys[{index}] ({key_id}): duplicate key value")

        aliases = spec.get("allowed_aliases") or []
        if not isinstance(aliases, list):
            raise ConfigError(f"api_keys[{index}]: 'allowed_aliases' must be a list")
        principals[secret] = Principal(
            key_id=key_id, allowed_aliases=frozenset(str(a) for a in aliases)
        )

        limits = spec.get("limits") or {}
        limiter.configure(
            key_id,
            LimitSpec(
                rpm=int(limits.get("rpm", 0)),
                tpm=int(limits.get("tpm", 0)),
                burst_multiplier=float(limits.get("burst_multiplier", 1.0)),
            ),
        )

        budget = spec.get("budget") or {}
        budgets.configure(
            key_id,
            BudgetSpec(
                hard_usd=float(budget.get("hard_usd", 0.0)),
                soft_usd=float(budget.get("soft_usd", 0.0)),
                window_s=float(budget.get("window_s", 86_400.0)),
            ),
        )

    return principals


def build_engine(config: Config) -> Engine:
    providers = build_providers(config)
    router = build_router(config, providers)

    limiter = RateLimiter()
    budgets = BudgetLedger()
    principals = build_principals(config, limiter, budgets)

    cache_cfg = config.raw.get("cache") or {}
    cache = ResponseCache(
        max_entries=int(cache_cfg.get("max_entries", 1024)),
        ttl_s=float(cache_cfg.get("ttl_s", 300.0)),
        enabled=bool(cache_cfg.get("enabled", True)),
        max_temperature=float(cache_cfg.get("max_temperature", 0.0)),
    )

    breaker_cfg = config.raw.get("circuit_breaker") or {}
    breakers = BreakerRegistry(
        BreakerPolicy(
            failure_threshold=int(breaker_cfg.get("failure_threshold", 5)),
            success_threshold=int(breaker_cfg.get("success_threshold", 2)),
            reset_timeout_s=float(breaker_cfg.get("reset_timeout_s", 20.0)),
            max_reset_timeout_s=float(breaker_cfg.get("max_reset_timeout_s", 300.0)),
            half_open_max_calls=int(breaker_cfg.get("half_open_max_calls", 3)),
        )
    )

    retry_cfg = config.raw.get("retry") or {}
    retry = RetryPolicy(
        max_attempts=int(retry_cfg.get("max_attempts", 3)),
        base_delay_s=float(retry_cfg.get("base_delay_s", 0.2)),
        max_delay_s=float(retry_cfg.get("max_delay_s", 8.0)),
        jitter=bool(retry_cfg.get("jitter", True)),
    )

    return Engine(
        providers=providers,
        router=router,
        principals=principals,
        limiter=limiter,
        budgets=budgets,
        cache=cache,
        breakers=breakers,
        retry=retry,
        metrics=Metrics(),
    )


def load_engine(path: str | Path) -> Engine:
    return build_engine(Config.from_file(path))


__all__ = ["Config", "build_engine", "load_engine"]
