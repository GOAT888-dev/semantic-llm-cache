from fastapi import APIRouter, Depends, HTTPException, status
import structlog

from app.api.schemas import QueryRequest, QueryResponse
from app.dependencies import get_cache_engine
from app.cache.engine import CacheEngine

logger = structlog.get_logger(__name__)
router = APIRouter()


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the semantic cache",
    description=(
        "Send a prompt. If a semantically similar prompt was cached recently "
        "(cosine similarity ≥ threshold), the cached LLM response is returned instantly. "
        "Otherwise, Ollama (local Llama 3.2) generates a fresh response which is then cached."
    ),
)
async def query(
    body: QueryRequest,
    engine: CacheEngine = Depends(get_cache_engine),
) -> QueryResponse:
    try:
        result = await engine.query(
            prompt=body.prompt,
            namespace=body.namespace,
            ttl=body.ttl,
        )
    except Exception as exc:
        logger.error("query_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Query failed: {exc}",
        )

    return QueryResponse(
        text=result.response["text"],
        model=result.response["model"],
        cache_hit=result.cache_hit,
        similarity_score=result.similarity_score,
        latency_ms=round(result.latency_ms, 2),
        namespace=body.namespace,
    )
