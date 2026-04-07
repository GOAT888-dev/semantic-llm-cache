import time
import structlog

from app.cache.embedder import Embedder
from app.cache.vector_store import VectorStore
from app.cache.redis_store import RedisStore, make_cache_key
from app.llm.ollama_client import OllamaClient
from app.monitoring.metrics import (
    CACHE_HITS,
    CACHE_MISSES,
    CACHE_LATENCY,
    LLM_LATENCY,
)
from app.config import get_settings

logger = structlog.get_logger(__name__)


class CacheResult:
    __slots__ = ("response", "cache_hit", "similarity_score", "latency_ms")

    def __init__(
        self,
        response: dict,
        cache_hit: bool,
        similarity_score: float | None,
        latency_ms: float,
    ) -> None:
        self.response = response
        self.cache_hit = cache_hit
        self.similarity_score = similarity_score
        self.latency_ms = latency_ms


class CacheEngine:
    """
    Core orchestrator: prompt → cached or fresh LLM response.

    Flow:
        1. Embed the incoming prompt (sentence-transformers, local)
        2. ANN search Qdrant for nearest cached prompt
        3. If similarity ≥ threshold → fetch response from Redis (HIT)
        4. Else → call Ollama, store embedding in Qdrant + response in Redis (MISS)

    Design decisions (see docs/adr/002-similarity-threshold.md):
    - Default threshold 0.92: empirically tuned to balance precision/recall
      on open-domain QA. Lower = more hits, higher hallucination risk.
    - Cache key = namespace:sha256(prompt) — exact match wins over ANN
      even if similarity would be 1.0, avoiding the Qdrant round-trip cost.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        redis_store: RedisStore,
        ollama_client: OllamaClient,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._redis = redis_store
        self._ollama = ollama_client
        self._threshold = get_settings().similarity_threshold

    async def query(
        self,
        prompt: str,
        namespace: str = "default",
        ttl: int | None = None,
    ) -> CacheResult:
        """
        Main entry point. Returns a CacheResult with the LLM response
        and cache metadata.
        """
        t_start = time.perf_counter()

        # --- Step 1: exact-match check (free, avoids embedding cost) ---
        exact_key = make_cache_key(namespace, prompt)
        cached = await self._redis.get(exact_key)
        if cached is not None:
            latency = (time.perf_counter() - t_start) * 1000
            CACHE_HITS.labels(namespace=namespace, reason="exact").inc()
            CACHE_LATENCY.observe(latency / 1000)
            logger.info("cache_hit_exact", namespace=namespace, latency_ms=round(latency, 2))
            return CacheResult(
                response=cached,
                cache_hit=True,
                similarity_score=1.0,
                latency_ms=latency,
            )

        # --- Step 2: embed the prompt ---
        vector = self._embedder.embed(prompt)

        # --- Step 3: ANN search ---
        hits = self._vector_store.search(vector, top_k=1)

        if hits and hits[0].score >= self._threshold:
            # --- Cache HIT via semantic similarity ---
            best = hits[0]
            cache_key = best.payload["cache_key"]
            cached = await self._redis.get(cache_key)

            if cached is not None:
                latency = (time.perf_counter() - t_start) * 1000
                CACHE_HITS.labels(namespace=namespace, reason="semantic").inc()
                CACHE_LATENCY.observe(latency / 1000)
                logger.info(
                    "cache_hit_semantic",
                    namespace=namespace,
                    score=round(best.score, 4),
                    latency_ms=round(latency, 2),
                )
                return CacheResult(
                    response=cached,
                    cache_hit=True,
                    similarity_score=best.score,
                    latency_ms=latency,
                )
            # Redis entry expired but Qdrant still has the vector → fall through to LLM

        # --- Step 4: cache MISS — call Ollama ---
        CACHE_MISSES.labels(namespace=namespace).inc()
        logger.info("cache_miss", namespace=namespace, prompt_preview=prompt[:60])

        llm_start = time.perf_counter()
        llm_response = await self._ollama.generate(prompt)
        llm_latency = (time.perf_counter() - llm_start) * 1000
        LLM_LATENCY.observe(llm_latency / 1000)

        response_payload = {
            "text": llm_response,
            "model": get_settings().ollama_model,
            "prompt": prompt,
        }

        # --- Step 5: store in Redis + Qdrant ---
        await self._redis.set(exact_key, response_payload, ttl=ttl)
        self._vector_store.upsert(vector, cache_key=exact_key)

        total_latency = (time.perf_counter() - t_start) * 1000
        CACHE_LATENCY.observe(total_latency / 1000)

        return CacheResult(
            response=response_payload,
            cache_hit=False,
            similarity_score=hits[0].score if hits else None,
            latency_ms=total_latency,
        )

    async def stats(self) -> dict:
        redis_stats = await self._redis.stats()
        return {
            "vector_count": self._vector_store.count(),
            "similarity_threshold": self._threshold,
            **redis_stats,
        }
