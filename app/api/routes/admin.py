from fastapi import APIRouter, Depends, Query
import structlog

from app.api.schemas import CacheStatsResponse, FlushResponse
from app.dependencies import get_cache_engine, get_redis_store, get_vector_store
from app.cache.engine import CacheEngine
from app.cache.redis_store import RedisStore
from app.cache.vector_store import VectorStore

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/cache", tags=["admin"])


@router.get("/stats", response_model=CacheStatsResponse, summary="Cache statistics")
async def cache_stats(engine: CacheEngine = Depends(get_cache_engine)) -> CacheStatsResponse:
    stats = await engine.stats()
    return CacheStatsResponse(**stats)


@router.delete("/flush", response_model=FlushResponse, summary="Flush cache entries")
async def flush_cache(
    namespace: str | None = Query(default=None, description="Flush only this namespace. Omit to flush all."),
    redis: RedisStore = Depends(get_redis_store),
    vectors: VectorStore = Depends(get_vector_store),
) -> FlushResponse:
    if namespace:
        deleted = await redis.flush_namespace(namespace)
        logger.warning("cache_flushed_namespace", namespace=namespace, deleted=deleted)
        return FlushResponse(
            deleted_keys=deleted,
            namespace=namespace,
            message=f"Flushed {deleted} keys from namespace '{namespace}'",
        )
    else:
        await redis.flush_all()
        vectors.delete_all()
        logger.warning("cache_flushed_all")
        return FlushResponse(
            deleted_keys=-1,
            namespace=None,
            message="Flushed entire cache (Redis + Qdrant)",
        )
