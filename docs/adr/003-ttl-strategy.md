# ADR 003 — TTL and cache eviction strategy

**Date**: 2024-06  
**Status**: Accepted

---

## Context

LLM responses are expensive to generate but can become stale. We need an
eviction strategy that balances:

1. **Freshness** — responses shouldn't be served indefinitely if the underlying
   knowledge may have changed
2. **Hit rate** — evicting too aggressively kills the cache's value
3. **Memory** — unbounded growth on Redis and Qdrant must be prevented

---

## Options considered

### Option A: No TTL (manual invalidation only)
- Maximises hit rate
- Responses never expire automatically
- Acceptable only for truly static knowledge (maths, historical facts)
- Rejected: too risky for general-purpose use

### Option B: Fixed TTL per entry
- Simple, predictable
- Every entry expires after N seconds regardless of access frequency
- Chosen for v1.0

### Option C: Sliding window TTL (reset on access)
- Popular entries stay warm indefinitely
- Harder to reason about memory usage
- `redis.expire()` resets the TTL on every read — adds a write on every hit
- Deferred to v2.0 (complexity not justified yet)

### Option D: Stale-while-revalidate
- Serve the cached response immediately, trigger async LLM refresh in background
- Best user-perceived latency
- Complex: requires a background worker, potential thundering-herd on expiry
- Deferred to v2.0

---

## Decision

**Fixed TTL, configurable via env var, default 3600s (1 hour).**

Additionally:
- Per-request TTL override via the `ttl` field in `QueryRequest` (60–86400s range)
- Qdrant vectors are NOT TTL'd — they outlive Redis entries
- When an ANN hit is found but Redis is expired, the system falls through to
  an LLM call and re-populates both stores (natural re-warm)

---

## Rationale

- Simple to reason about, simple to operate
- Per-request TTL override covers the main heterogeneous use case:
  short TTL for news/current-events queries, long TTL for stable technical docs
- Redis TTL is enforced by Redis itself — no background eviction worker needed
- Qdrant vectors surviving Redis expiry means ANN index stays warm even as
  responses cycle out — the next miss for a similar prompt re-populates Redis
  faster than a cold cache (embedding already indexed)

---

## Memory cap

Redis: relies on `maxmemory` + `allkeys-lru` policy if configured by the operator.
Not set by default in this project (development mode); production deployments
should set `REDIS_MAXMEMORY` in the compose file.

Qdrant: `MAX_CACHE_ENTRIES` env var controls a soft cap checked before upsert
(future work: implement; v1.0 relies on disk capacity of the named volume).

---

## Consequences

- **Positive**: Predictable memory usage with Redis TTL
- **Positive**: No background worker required
- **Negative**: A very popular entry might expire and cause a thundering herd
  of LLM calls at the same moment (mitigate with jittered TTL in v2.0)
- **Negative**: Qdrant grows unbounded in v1.0 (acceptable for portfolio scale)
