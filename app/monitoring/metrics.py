from prometheus_client import Counter, Histogram, Gauge

# ── Cache hit/miss counters ──────────────────────────────────────────────────
CACHE_HITS = Counter(
    "slc_cache_hits_total",
    "Total number of cache hits",
    labelnames=["namespace", "reason"],   # reason: exact | semantic
)

CACHE_MISSES = Counter(
    "slc_cache_misses_total",
    "Total number of cache misses (LLM called)",
    labelnames=["namespace"],
)

# ── Latency histograms ───────────────────────────────────────────────────────
CACHE_LATENCY = Histogram(
    "slc_request_latency_seconds",
    "End-to-end request latency (cache hit or miss)",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)

LLM_LATENCY = Histogram(
    "slc_llm_latency_seconds",
    "Ollama LLM generation latency",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0],
)

EMBED_LATENCY = Histogram(
    "slc_embed_latency_seconds",
    "Prompt embedding latency",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25],
)

# ── Gauges ───────────────────────────────────────────────────────────────────
VECTOR_COUNT = Gauge(
    "slc_vector_store_count",
    "Number of vectors stored in Qdrant",
)

REDIS_KEY_COUNT = Gauge(
    "slc_redis_key_count",
    "Number of keys in Redis cache",
)
