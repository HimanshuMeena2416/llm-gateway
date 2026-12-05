"""Provider adapters and the registry used by configuration."""

from __future__ import annotations

from gateway.providers.anthropic import AnthropicProvider
from gateway.providers.base import BaseProvider, Pricing, Provider
from gateway.providers.echo import EchoProvider
from gateway.providers.http import HTTPProvider
from gateway.providers.openai import OpenAIProvider

#: ``kind`` in the YAML config maps to one of these classes.
REGISTRY: dict[str, type] = {
    "openai": OpenAIProvider,
    "openai_compatible": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "echo": EchoProvider,
}

__all__ = [
    "AnthropicProvider",
    "BaseProvider",
    "EchoProvider",
    "HTTPProvider",
    "OpenAIProvider",
    "Pricing",
    "Provider",
    "REGISTRY",
]
