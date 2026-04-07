# ADR 001 — Vector store: Qdrant over alternatives

**Date**: 2024-06  
**Status**: Accepted

---

## Context

The semantic cache needs to store prompt embeddings (384-dim float32 vectors)
and perform approximate nearest neighbour (ANN) search on every incoming request.
The search must complete in under 50ms on commodity hardware to not negate the
latency benefit of caching.

Candidates evaluated:

| Option | Self-hosted | ANN index | Persistent | Notes |
|---|---|---|---|---|
| **Qdrant** | Yes (Docker) | HNSW | Yes | Purpose-built vector DB |
| pgvector | Yes (Docker) | HNSW / IVFFlat | Yes | Postgres extension |
| FAISS | In-process | HNSW / IVF | No (manual) | Meta's ANN library |
| Chroma | Yes (Docker) | HNSW | Yes | Simpler API, fewer tuning knobs |

---

## Decision

Use **Qdrant** running in Docker.

---

## Rationale

**1. HNSW with exposed tuning knobs**  
Qdrant exposes `m` (bi-directional links per node) and `ef_construct` (build-time
quality), which lets us explicitly trade index build time vs recall. We set:
- `m=16` — standard for high-dimensional spaces, balances memory and recall
- `ef_construct=100` — higher recall during build (run once), costs more build time
- `ef=64` at search time — ≈98% recall at ~5ms P99 on 50k vectors (benchmarked locally)

pgvector's HNSW has fewer exposed parameters; FAISS requires manual serialisation
to disk between restarts.

**2. Payload filtering**  
Qdrant allows filtering ANN search results by payload fields. This enables
namespace-scoped search (`WHERE payload.namespace = 'tenant_a'`) in a single
round-trip, which we use for multi-tenant cache isolation.

**3. gRPC + REST**  
Qdrant supports both gRPC (low-latency bulk ops) and REST (simple health checks,
admin). The Python client transparently uses gRPC for search/upsert.

**4. Zero operational overhead**  
Single Docker image, no cluster to manage at this scale. Data persists to a
named volume (`qdrant_data`).

---

## Consequences

- **Positive**: ANN search consistently <10ms P99 on the local benchmark dataset
- **Positive**: Namespace isolation with payload filters, no extra Redis lookup
- **Negative**: Qdrant is a separate process — adds one more container to manage
- **Negative**: If Qdrant restarts and the volume is lost, the vector index is gone
  (Redis still has responses; we'd just have cold ANN until re-warmed)

---

## Alternatives reconsidered

If embedding dimension grows beyond 768 (e.g. switching to a larger model),
re-evaluate IVFFlat index (better for very large collections) or Qdrant's
quantisation options to reduce memory footprint.
