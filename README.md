# llm-gateway

One OpenAI-compatible endpoint in front of many LLM providers, with the
operational layer that production traffic actually needs: **model-alias
routing, retries with jittered backoff, per-provider circuit breaking,
token-bucket rate limits, response caching, and per-key cost budgets.**

Point any existing OpenAI client at it and nothing in your application
changes:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-gw-...")
client.chat.completions.create(
    model="fast",                       # an alias, not a vendor model id
    messages=[{"role": "user", "content": "Summarise this incident report."}],
)
```

`fast` might be Groq today, OpenAI tomorrow, and both-with-failover on a bad
afternoon. That is a config change, not a deploy of every service you own.

---

## Why a gateway

Calling a vendor SDK directly from each service means every service
re-implements the same five things, badly and inconsistently:

| Problem | What happens without a gateway | What this does |
| --- | --- | --- |
| A provider has a bad 20 minutes | Every caller retries into the outage until its own timeout | Circuit opens after N failures; traffic fails over instantly |
| Vendor rate limits | Scattered 429s, no backpressure, no fairness between teams | Token buckets per API key on **both** requests/min and tokens/min |
| Cost | Discovered in next month's invoice | Per-key rolling-window budgets with soft warnings and hard refusals |
| Repeated identical prompts | Paid for twice | Content-addressed cache, deterministic requests only |
| Swapping or A/B-testing models | Code change in every service | Aliases, weights and strategies in YAML |

---

## Architecture

```
                 ┌────────────── POST /v1/chat/completions ──────────────┐
                 │                                                       │
            ┌────▼─────┐   cheap rejections first, in this order         │
            │  auth    │   (never spend money on a call you will refuse) │
            └────┬─────┘                                                 │
            ┌────▼─────┐                                                 │
            │  route   │  alias ──► [ (provider, model), ... ]           │
            └────┬─────┘                                                 │
            ┌────▼─────┐  hit ───────────────────────────────────────────►│
            │  cache   │                                                 │
            └────┬─────┘                                                 │
            ┌────▼─────┐  over limit ──► 429 + Retry-After               │
            │  limits  │                                                 │
            └────┬─────┘                                                 │
            ┌────▼─────┐  over cap ────► 402                             │
            │  budget  │                                                 │
            └────┬─────┘                                                 │
                 │                                                       │
    ┌────────────▼──────────── attempt loop ───────────────────────┐     │
    │  for each candidate target:                                   │     │
    │    breaker open?  ──► skip, no network call                    │     │
    │    call provider  ──► retry transient faults (backoff+jitter)  │     │
    │    exhausted?     ──► FAIL OVER to the next provider          │     │
    └────────────┬──────────────────────────────────────────────────┘     │
                 │ usage · cost · latency · breaker state · metrics       │
                 └───────────────────────────────────────────────────────►┘
```

The ordering is the design. Auth, routing, cache, limits and budget all sit
**above** the attempt loop, so a throttled or over-budget caller never reaches
an upstream at all.

---

## Quick start

No API keys and no network required — the `echo` provider is deterministic and
runs in-process:

```bash
python -m pip install -e '.[dev]'
make demo        # offline walkthrough: failover, breaker, cache, limits, budget
make test        # 110 tests, all offline, 90% coverage
```

Then run it for real:

```bash
cp .env.example .env     # fill in the providers you actually use
set -a && . ./.env && set +a
make check               # validate config without binding a port
make serve               # http://localhost:8080
```

```bash
curl -s localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_KEY_TEAM_SEARCH" \
  -H 'Content-Type: application/json' \
  -d '{"model":"fast","messages":[{"role":"user","content":"hello"}]}' | jq
```

---

## Configuration

Everything is one YAML file. Secrets are **never** in it: `api_key_env` and
`key_env` name environment variables, read once at startup, and a missing
variable is a boot-time error rather than a 3am surprise.

```yaml
providers:
  groq:
    kind: openai_compatible          # any vendor that clones the OpenAI shape
    api_key_env: GROQ_API_KEY
    base_url: https://api.groq.com/openai/v1
    pricing: { prompt_per_mtok: 0.05, completion_per_mtok: 0.08 }

  openai:
    kind: openai
    api_key_env: OPENAI_API_KEY
    pricing: { prompt_per_mtok: 0.15, completion_per_mtok: 0.60 }

  fallback:
    kind: echo                       # deterministic, offline, free

routes:
  fast:
    strategy: priority               # strict order; later targets are failover
    targets:
      - { provider: groq,     model: llama-3.1-8b-instant, priority: 0 }
      - { provider: openai,   model: gpt-4o-mini,          priority: 1 }
      - { provider: fallback, model: echo-1,               priority: 9 }

api_keys:
  - id: team-search
    key_env: GATEWAY_KEY_TEAM_SEARCH
    allowed_aliases: [fast]
    limits: { rpm: 600, tpm: 400000, burst_multiplier: 1.5 }
    budget: { soft_usd: 40, hard_usd: 50, window_s: 86400 }
```

See [`config.example.yaml`](config.example.yaml) for every option.

### Routing strategies

| Strategy | Head of the chain | Use it for |
| --- | --- | --- |
| `priority` | Lowest `priority` value | A primary with explicit fallbacks |
| `cheapest` | Lowest projected cost for *this* request | Bulk, cost-sensitive traffic |
| `lowest_latency` | Lowest observed EWMA latency | Interactive paths |
| `round_robin` | Rotates each call | Even load across equals |
| `weighted` | Deterministic weighted split | Canaries and A/B tests |

Every strategy returns a **full permutation** of the route's targets, never a
single pick. The head is the preference; the tail is the failover chain. A
healthy-but-expensive provider still beats no answer.

---

## The parts worth reading

**[`limits.py`](gateway/limits.py) — two-dimensional token buckets.**
LLM traffic is metered on requests *and* tokens, and those behave differently.
Tokens are charged twice: an estimate before the call (so an over-limit caller
is refused without spending money) and a reconciliation after it (because a
request can legally consume far more than it predicted). Buckets refill
continuously instead of resetting on a window boundary — fixed windows cause a
stampede at the top of every minute. If the token bucket refuses after the
request bucket has already paid, the request unit is **refunded**, so a
throttled caller isn't charged twice for one rejection.

**[`resilience.py`](gateway/resilience.py) — circuit breaking.**
Retrying alone makes an outage worse: every caller hammers the dead provider
until its own timeout. `closed → open → half_open` converts a provider outage
from "slow failure for everyone" into "instant failover". Half-open admits a
*bounded* number of probes; one probe failure re-opens the breaker with an
exponentially longer, capped cooldown. Retries use **full jitter**
(`U(0, delay)`), which is what stops a fleet of workers retrying in lockstep
after a shared blip.

**[`engine.py`](gateway/engine.py) — the pipeline.**
Retry *within* a provider, fail over *across* providers, and keep those two
budgets separate. Permanent faults (a 400) consume one attempt, not three.
Streaming fails over only before the first byte: once tokens have reached the
client, switching provider mid-response would splice two different completions
together, so a mid-stream break is surfaced as an error instead of being
papered over.

**[`cache.py`](gateway/cache.py) — caching with a conscience.**
Only `temperature <= 0` is cacheable. Serving a cached completion for a
sampling request would silently turn a sampling endpoint into a constant, so
the policy refuses to store those at all. Cache hits report `cost_usd: 0` and
`attempts: 0` rather than replaying the original call's numbers into your
metrics.

---

## Observability

`GET /healthz` returns live circuit states, cache hit rate, EWMA latency per
provider, remaining rate-limit allowance and budget spend per key.

`GET /metrics` exposes Prometheus text format — hand-rolled, so the hot path
carries no extra dependency:

```
llm_gateway_requests_total{alias="fast",outcome="success",provider="groq"}
llm_gateway_provider_attempts_total{outcome="circuit_open",provider="openai"}
llm_gateway_tokens_total{kind="completion",provider="groq"}
llm_gateway_cost_usd_total{provider="groq"}
llm_gateway_request_duration_seconds_bucket{alias="fast",le="0.5"}
llm_gateway_circuit_state{provider="openai"}        # 0 closed, 1 half_open, 2 open
```

Every response also carries an `x_gateway` block — which provider served it,
whether it was cached, how many attempts it took, and what it cost — so a slow
request can be explained without digging through logs.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-compatible, buffered or SSE streaming |
| `GET /v1/models` | Aliases with their targets and strategy |
| `GET /healthz` | Live operational state |
| `GET /metrics` | Prometheus exposition |

Errors keep the OpenAI envelope and use meaningful status codes: `400` invalid
request, `401` bad key, `402` budget exceeded, `404` unknown alias, `429` rate
limited (with `Retry-After`), `502` all providers failed (with a per-provider
failure map), `503` circuit open.

---

## Tests

```bash
make test     # 110 tests, offline, ~0.8s
make cover    # 90% line coverage
make lint     # ruff
```

Vendor adapters are driven through `httpx.MockTransport`, so request
building and response parsing run against byte-level fixtures — including the
status-code table that decides what is worth retrying, because misclassifying a
permanent `400` as retryable is how you triple a bill.

Everything else: faults are **injected at the provider boundary**, not mocked out of the code
path under test — `EchoProvider(fail_times=2)` makes a provider that is briefly
unhealthy, `always_fail=True` makes a dead region. So the failover, breaker and
retry tests exercise the real `engine.py` loop rather than a stand-in for it.

---

## Not in scope

Honest limits, so you know what you are adopting:

- **Single process.** Rate-limit buckets, breaker state and the cache are
  in-memory. Running N replicas gives you N× the configured limits. A shared
  Redis backend for the limiter and cache is the obvious next step.
- **Token estimation is heuristic** (~4 chars/token) for pre-flight decisions.
  Actual vendor counts are used for accounting and reconciliation.
- **No semantic cache.** Exact-match only; near-duplicate prompts miss.
- **No tool-calling passthrough** yet — text completions only.

## License

MIT — see [LICENSE](LICENSE).
