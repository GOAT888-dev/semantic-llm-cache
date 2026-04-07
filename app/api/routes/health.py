from fastapi import APIRouter, Depends
import structlog

from app.api.schemas import HealthResponse
from app.dependencies import get_ollama_client, get_redis_store
from app.llm.ollama_client import OllamaClient
from app.cache.redis_store import RedisStore

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health(
    ollama: OllamaClient = Depends(get_ollama_client),
    redis: RedisStore = Depends(get_redis_store),
) -> HealthResponse:
    ollama_ok = await ollama.is_healthy()

    try:
        await redis._redis.ping()
        redis_ok = True
    except Exception:
        redis_ok = False

    # Qdrant healthcheck via HTTP (simple, no extra client needed)
    import httpx
    from app.config import get_settings
    s = get_settings()
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(f"http://{s.qdrant_host}:{s.qdrant_port}/healthz")
            qdrant_ok = r.status_code == 200
    except Exception:
        qdrant_ok = False

    overall = "healthy" if all([ollama_ok, redis_ok, qdrant_ok]) else "degraded"
    return HealthResponse(
        status=overall,
        ollama_healthy=ollama_ok,
        redis_healthy=redis_ok,
        qdrant_healthy=qdrant_ok,
    )
