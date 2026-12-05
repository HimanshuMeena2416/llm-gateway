"""llm-gateway: one endpoint in front of many LLM providers.

Routing by model alias, retry with jittered backoff, per-provider circuit
breaking, token-bucket rate limits, response caching, and per-key cost budgets
behind an OpenAI-compatible API.
"""

from gateway.budget import BudgetLedger, BudgetSpec
from gateway.cache import ResponseCache
from gateway.config import Config, build_engine, load_engine
from gateway.engine import Engine, Principal
from gateway.limits import LimitSpec, RateLimiter, TokenBucket
from gateway.metrics import Metrics
from gateway.resilience import BreakerPolicy, CircuitBreaker, RetryPolicy, State
from gateway.routing import Route, Router, Strategy, Target
from gateway.types import ChatRequest, ChatResponse, Message, Usage

__version__ = "0.1.0"

__all__ = [
    "BreakerPolicy",
    "BudgetLedger",
    "BudgetSpec",
    "ChatRequest",
    "ChatResponse",
    "CircuitBreaker",
    "Config",
    "Engine",
    "LimitSpec",
    "Message",
    "Metrics",
    "Principal",
    "RateLimiter",
    "ResponseCache",
    "RetryPolicy",
    "Route",
    "Router",
    "State",
    "Strategy",
    "Target",
    "TokenBucket",
    "Usage",
    "__version__",
    "build_engine",
    "load_engine",
]
