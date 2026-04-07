from contextlib import asynccontextmanager
import structlog
import redis.asyncio as aioredis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

from app.config import get_settings
from app.api.routes import query, admin, health

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: create Redis connection pool. Shutdown: close it cleanly."""
    settings = get_settings()

    logger.info("startup_begin", env=settings.app_env)
    app.state.redis = aioredis.from_url(
        settings.redis_url,
        encoding="utf-8",
        decode_responses=True,
        max_connections=20,
    )
    logger.info("redis_connected", url=settings.redis_url)

    yield

    logger.info("shutdown_begin")
    await app.state.redis.aclose()
    logger.info("shutdown_complete")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Semantic LLM Cache",
        description=(
            "A drop-in caching proxy for LLM APIs. "
            "Uses ANN search (Qdrant) to return cached responses for semantically similar prompts. "
            "Runs fully locally — no cloud services, no API keys."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount Prometheus metrics at /metrics
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    # Routers
    app.include_router(query.router, tags=["cache"])
    app.include_router(admin.router)
    app.include_router(health.router)

    return app


app = create_app()
