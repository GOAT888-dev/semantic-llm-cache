import redis.asyncio as aioredis
from functools import lru_cache
from fastapi import Request

from app.config import get_settings
from app.cache.embedder import Embedder
from app.cache.vector_store import VectorStore
from app.cache.redis_store import RedisStore
from app.cache.engine import CacheEngine
from app.llm.ollama_client import OllamaClient


# ── Singletons (created once at startup, shared across requests) ─────────────

@lru_cache(maxsize=1)
def _get_embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def _get_vector_store() -> VectorStore:
    return VectorStore()


@lru_cache(maxsize=1)
def _get_ollama_client() -> OllamaClient:
    return OllamaClient()


# Redis client is stored on app.state so it's properly closed on shutdown
def get_redis_client(request: Request) -> aioredis.Redis:
    return request.app.state.redis


# ── FastAPI dependency functions ─────────────────────────────────────────────

def get_embedder() -> Embedder:
    return _get_embedder()


def get_vector_store() -> VectorStore:
    return _get_vector_store()


def get_ollama_client() -> OllamaClient:
    return _get_ollama_client()


def get_redis_store(request: Request) -> RedisStore:
    return RedisStore(client=get_redis_client(request))


def get_cache_engine(request: Request) -> CacheEngine:
    return CacheEngine(
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        redis_store=get_redis_store(request),
        ollama_client=get_ollama_client(),
    )
