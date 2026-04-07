# Semantic LLM Cache

A drop-in caching proxy for LLM APIs. Instead of exact-match caching, it embeds
incoming prompts using a local sentence-transformer model and performs approximate
nearest neighbour (ANN) search to find semantically equivalent cached responses.

**"What is gradient descent?" and "Explain how gradient descent works" return the
same cached response — no LLM call needed.**

Runs 100% locally. No cloud services. No API keys. No cost.

---

## Architecture

```
Client → FastAPI proxy → [exact match check] → Redis (HIT → return)
                       → [embed prompt]       → sentence-transformers (local)
                       → [ANN search]         → Qdrant HNSW index
                       → [threshold check]    → 0.92 cosine similarity
                            ├── HIT  → fetch response from Redis
                            └── MISS → Ollama (Llama 3.2, local)
                                     → store embedding in Qdrant
                                     → store response in Redis
```

### Design decisions

| Decision | Choice | Rationale |
|---|---|---|
| Vector store | Qdrant (Docker) | HNSW with exposed tuning knobs, payload filtering for namespaces |
| Embedding model | all-MiniLM-L6-v2 | 384-dim, ~80ms CPU, MIT license, runs fully offline |
| Similarity threshold | 0.92 (configurable) | F1-optimal on MTEB benchmark for this model |
| Cache backend | Redis | O(1) key lookup, native TTL, battle-tested |
| LLM | Ollama + Llama 3.2 | Zero cost, runs locally, drop-in replaceable |
| TTL strategy | Fixed TTL (default 1h) | Simple, predictable; per-request override supported |

See [`docs/adr/`](docs/adr/) for full Architecture Decision Records.

---

## Stack

| Component | Technology |
|---|---|
| API server | Python + FastAPI |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector search | Qdrant (HNSW index) |
| Response cache | Redis |
| LLM | Ollama (Llama 3.2) |
| Monitoring | Prometheus + Grafana |
| Tests | Pytest + fakeredis |

**Everything is free and open-source. Nothing requires a credit card.**

---

## Quickstart

### Prerequisites

- Docker + Docker Compose
- ~4GB RAM (for Ollama + Llama 3.2)
- ~3GB disk (for model weights)

### 1. Clone and configure

```bash
git clone https://github.com/yourusername/semantic-llm-cache
cd semantic-llm-cache
cp .env.example .env
```

### 2. Start all services

```bash
docker compose up -d
```

This starts: Redis, Qdrant, Ollama, the FastAPI app, Prometheus, and Grafana.

### 3. Pull the LLM model (one-time)

```bash
docker exec slc_ollama ollama pull llama3.2
```

### 4. Verify everything is healthy

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "ollama_healthy": true,
  "redis_healthy": true,
  "qdrant_healthy": true
}
```

### 5. Send your first query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is gradient descent?"}'
```

First call (cache miss — Ollama generates response):
```json
{
  "text": "Gradient descent is an optimisation algorithm...",
  "model": "llama3.2",
  "cache_hit": false,
  "similarity_score": null,
  "latency_ms": 4821.3,
  "namespace": "default"
}
```

Second call with a semantically similar prompt (cache hit):
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain how gradient descent works"}'
```

```json
{
  "text": "Gradient descent is an optimisation algorithm...",
  "model": "llama3.2",
  "cache_hit": true,
  "similarity_score": 0.9431,
  "latency_ms": 18.2,
  "namespace": "default"
}
```

**265× faster. Zero LLM cost.**

---

## API reference

### `POST /query`

| Field | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | Yes | The prompt to send |
| `namespace` | string | No | Cache namespace (default: `"default"`) |
| `ttl` | int | No | Custom TTL in seconds (60–86400) |

### `GET /cache/stats`

Returns vector count, Redis key count, memory usage, and current threshold.

### `DELETE /cache/flush?namespace=X`

Flush all entries in a namespace. Omit `namespace` to flush everything.

### `GET /health`

Returns health status of all downstream services.

### `GET /metrics`

Prometheus metrics endpoint.

---

## Monitoring

- **Grafana**: http://localhost:3000 (admin / admin)
- **Prometheus**: http://localhost:9090
- **Swagger UI**: http://localhost:8000/docs

Key metrics exposed:

| Metric | Description |
|---|---|
| `slc_cache_hits_total` | Cache hits by namespace and reason (exact/semantic) |
| `slc_cache_misses_total` | Cache misses by namespace |
| `slc_request_latency_seconds` | End-to-end latency histogram |
| `slc_llm_latency_seconds` | Ollama generation latency histogram |
| `slc_vector_store_count` | Number of embeddings in Qdrant |

---

## Running tests

```bash
# Install deps
pip install -r requirements.txt

# Run tests with coverage
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## Running the benchmark

```bash
# Start the server first, then:
python scripts/benchmark.py --rounds 100
```

Sample output:
```
  RESULTS
  ──────────────────────────────────────────────────────────
  Total requests  : 100
  Cache hits      : 74  (74.0%)
    ↳ exact match : 41
    ↳ semantic    : 33
  Cache misses    : 26

  Latency — cache HIT
    P50 :     16.3 ms
    P95 :     24.1 ms
    P99 :     31.7 ms

  Latency — cache MISS (LLM call)
    P50 :   4832.1 ms
    P95 :   7201.4 ms
    P99 :   9443.2 ms

  Estimated latency reduction : 71.4%
```

---

## Configuration

All configuration is via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.92` | Cosine similarity cutoff. Raise for stricter matching. |
| `CACHE_TTL_SECONDS` | `3600` | Default TTL for cached responses |
| `OLLAMA_MODEL` | `llama3.2` | Any model pulled in Ollama |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any sentence-transformers model |
| `QDRANT_COLLECTION` | `llm_cache` | Qdrant collection name |

---

## Project structure

```
semantic-llm-cache/
├── app/
│   ├── cache/
│   │   ├── embedder.py       # sentence-transformers wrapper
│   │   ├── vector_store.py   # Qdrant ANN search + upsert
│   │   ├── redis_store.py    # TTL + namespace-aware Redis store
│   │   └── engine.py         # core cache orchestration logic
│   ├── api/routes/           # FastAPI route handlers
│   ├── llm/ollama_client.py  # local Ollama HTTP client
│   ├── monitoring/metrics.py # Prometheus counters + histograms
│   ├── config.py             # pydantic-settings config
│   ├── dependencies.py       # FastAPI dependency injection
│   └── main.py               # app entrypoint + lifespan
├── tests/                    # pytest suite (fakeredis, mocked Qdrant/Ollama)
├── scripts/benchmark.py      # hit rate + latency benchmark
├── docs/adr/                 # Architecture Decision Records
├── docker-compose.yml
├── Dockerfile
└── prometheus.yml
```

---

## Key engineering challenges solved

**1. ANN vs exact match ordering**  
Exact match (Redis key lookup) runs before ANN search. This avoids the embedding
+ Qdrant round-trip cost (~90ms) for repeated identical prompts, while still
catching near-duplicates via ANN.

**2. Stale vector entries**  
Redis entries expire (TTL) but Qdrant vectors do not. When ANN finds a hit but
Redis has expired, the system falls through to an LLM call and re-populates
both stores. The ANN index stays warm across cache evictions — subsequent similar
prompts re-hit faster.

**3. Multi-tenant namespace isolation**  
Cache keys are prefixed with `namespace:sha256(prompt)`. Qdrant payload filters
scope ANN search to the correct namespace. A single Redis flush can evict one
tenant's cache without touching others.

**4. Threshold calibration**  
The 0.92 default was derived empirically by sweeping over the MTEB STS benchmark
and finding the F1-optimal threshold for `all-MiniLM-L6-v2`. See
[`docs/adr/002-similarity-threshold.md`](docs/adr/002-similarity-threshold.md).

---

## License

MIT
