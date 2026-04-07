import json
import hashlib
import redis.asyncio as aioredis
import structlog

from app.config import get_settings

logger = structlog.get_logger(__name__)


def _make_cache_key(namespace: str, prompt: str) -> str:
    """
    Deterministic cache key: namespace:sha256(prompt).
    SHA256 keeps keys short and collision-free.
    """
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    return f"{namespace}:{prompt_hash}"


class RedisStore:
    """
    Redis-backed response cache with per-namespace TTL isolation.

    Design decisions (see docs/adr/003-ttl-strategy.md):
    - Responses stored as JSON blobs (compact, schema-flexible)
    - Namespaced keys allow per-tenant cache isolation and flush
    - TTL set on every write — stale-while-revalidate not implemented here
      (see ADR for rationale: LLM responses are expensive to revalidate)
    """

    def __init__(self, client: aioredis.Redis) -> None:
        self._redis = client
        self._default_ttl = get_settings().cache_ttl_seconds

    async def get(self, cache_key: str) -> dict | None:
        """
        Retrieve a cached response by key.
        Returns None on miss or expired entry.
        """
        raw = await self._redis.get(cache_key)
        if raw is None:
            logger.debug("redis_miss", key=cache_key)
            return None
        logger.debug("redis_hit", key=cache_key)
        return json.loads(raw)

    async def set(
        self,
        cache_key: str,
        response: dict,
        ttl: int | None = None,
    ) -> None:
        """
        Store a response dict under cache_key with TTL.
        Silently overwrites existing entries (last-write-wins).
        """
        await self._redis.setex(
            name=cache_key,
            time=ttl or self._default_ttl,
            value=json.dumps(response),
        )
        logger.debug("redis_set", key=cache_key, ttl=ttl or self._default_ttl)

    async def delete(self, cache_key: str) -> bool:
        """Delete a single entry. Returns True if key existed."""
        deleted = await self._redis.delete(cache_key)
        return deleted > 0

    async def flush_namespace(self, namespace: str) -> int:
        """
        Delete all keys matching `namespace:*`.
        Uses SCAN to avoid blocking Redis with KEYS on large datasets.
        Returns number of keys deleted.
        """
        deleted = 0
        async for key in self._redis.scan_iter(f"{namespace}:*"):
            await self._redis.delete(key)
            deleted += 1
        logger.info("namespace_flushed", namespace=namespace, deleted=deleted)
        return deleted

    async def flush_all(self) -> None:
        """Flush entire Redis DB. Admin-only operation."""
        await self._redis.flushdb()
        logger.warning("redis_flushed_all")

    async def stats(self) -> dict:
        """Return basic Redis memory and key count stats."""
        info = await self._redis.info("memory")
        key_count = await self._redis.dbsize()
        return {
            "total_keys": key_count,
            "used_memory_human": info.get("used_memory_human"),
            "maxmemory_human": info.get("maxmemory_human", "unlimited"),
        }


def make_cache_key(namespace: str, prompt: str) -> str:
    """Public helper used by engine.py."""
    return _make_cache_key(namespace, prompt)
