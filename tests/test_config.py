"""Configuration is a boot-time contract: bad config must fail loudly, now."""

from __future__ import annotations

import pytest

from gateway.config import Config, build_engine
from gateway.errors import ConfigError
from gateway.routing import Strategy

BASE = {
    "providers": {
        "a": {"kind": "echo", "pricing": {"prompt_per_mtok": 1.0}},
        "b": {"kind": "echo"},
    },
    "routes": {
        "fast": {
            "strategy": "priority",
            "targets": [
                {"provider": "a", "model": "m1"},
                {"provider": "b", "model": "m2", "priority": 5},
            ],
        }
    },
}


def build(overrides: dict | None = None):
    data = {k: (v.copy() if isinstance(v, dict) else v) for k, v in BASE.items()}
    data.update(overrides or {})
    return build_engine(Config.from_dict(data))


def test_a_minimal_config_builds_a_working_engine():
    engine = build()
    assert sorted(engine.providers) == ["a", "b"]
    assert engine.router.aliases == ["fast"]
    route = engine.router.route("fast")
    assert route.strategy is Strategy.PRIORITY
    assert engine.providers["a"].pricing.prompt_per_mtok == 1.0


def test_missing_providers_section_is_rejected():
    with pytest.raises(ConfigError, match="providers"):
        build_engine(Config.from_dict({"routes": BASE["routes"]}))


def test_missing_routes_section_is_rejected():
    with pytest.raises(ConfigError, match="routes"):
        build_engine(Config.from_dict({"providers": BASE["providers"]}))


def test_unknown_provider_kind_lists_the_known_kinds():
    with pytest.raises(ConfigError, match="unknown kind"):
        build({"providers": {"a": {"kind": "telepathy"}}})


def test_a_route_pointing_at_an_undeclared_provider_is_rejected():
    with pytest.raises(ConfigError, match="unknown provider"):
        build({"routes": {"fast": {"targets": [{"provider": "ghost", "model": "m"}]}}})


def test_unknown_strategy_lists_the_known_strategies():
    with pytest.raises(ConfigError, match="unknown strategy"):
        build(
            {
                "routes": {
                    "fast": {
                        "strategy": "vibes",
                        "targets": [{"provider": "a", "model": "m"}],
                    }
                }
            }
        )


def test_a_real_provider_without_its_env_var_fails_at_boot(monkeypatch):
    monkeypatch.delenv("MISSING_KEY_VAR", raising=False)
    with pytest.raises(ConfigError, match="unset or empty"):
        build({"providers": {"a": {"kind": "openai", "api_key_env": "MISSING_KEY_VAR"}}})


def test_api_keys_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("GW_TEST_KEY", "s3cret")
    engine = build(
        {
            "api_keys": [
                {
                    "id": "team",
                    "key_env": "GW_TEST_KEY",
                    "allowed_aliases": ["fast"],
                    "limits": {"rpm": 10, "tpm": 1000},
                    "budget": {"hard_usd": 5, "soft_usd": 4},
                }
            ]
        }
    )
    principal = engine.principals["s3cret"]
    assert principal.key_id == "team"
    assert principal.may_use("fast") and not principal.may_use("other")
    assert engine.limiter.spec("team").rpm == 10
    assert engine.budgets.spec("team").hard_usd == 5.0


def test_duplicate_key_values_are_rejected(monkeypatch):
    monkeypatch.setenv("GW_DUP_A", "same")
    monkeypatch.setenv("GW_DUP_B", "same")
    with pytest.raises(ConfigError, match="duplicate key"):
        build(
            {
                "api_keys": [
                    {"id": "one", "key_env": "GW_DUP_A"},
                    {"id": "two", "key_env": "GW_DUP_B"},
                ]
            }
        )


def test_cache_retry_and_breaker_sections_are_applied():
    engine = build(
        {
            "cache": {"enabled": True, "ttl_s": 42, "max_entries": 7},
            "retry": {"max_attempts": 9, "base_delay_s": 1.5, "jitter": False},
            "circuit_breaker": {"failure_threshold": 2, "reset_timeout_s": 3},
        }
    )
    assert engine.cache.ttl_s == 42 and engine.cache.max_entries == 7
    assert engine.retry.max_attempts == 9 and engine.retry.jitter is False
    assert engine.breakers.policy.failure_threshold == 2


def test_a_missing_config_file_is_a_config_error():
    with pytest.raises(ConfigError, match="not found"):
        Config.from_file("definitely/not/here.yaml")


def test_the_shipped_example_config_is_valid_yaml_and_parses():
    config = Config.from_file("config.example.yaml")
    assert "providers" in config.raw and "routes" in config.raw
    # Every route target must name a declared provider.
    declared = set(config.raw["providers"])
    for alias, spec in config.raw["routes"].items():
        for target in spec["targets"]:
            assert target["provider"] in declared, f"{alias} -> {target['provider']}"


def test_an_empty_cache_is_not_mistaken_for_no_cache():
    """ResponseCache defines __len__, so an empty one is falsy.

    Building the engine with `cache or ResponseCache()` would therefore throw
    away a perfectly good configured cache. Regression guard.
    """
    engine = build({"cache": {"enabled": True, "ttl_s": 99}})
    assert len(engine.cache) == 0
    assert engine.cache.ttl_s == 99
    assert engine.cache.enabled is True
