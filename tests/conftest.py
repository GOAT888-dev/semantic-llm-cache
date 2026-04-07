import pytest
import fakeredis.aioredis as fakeredis
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock

from app.main import app
from app.cache.redis_store import RedisStore
from app.cache.engine import CacheEngine
from app.cache.embedder import Embedder
from app.cache.vector_store import VectorStore
from app.llm.ollama_client import OllamaClient
from app import dependencies


@pytest.fixture
def fake_redis_client():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def redis_store(fake_redis_client):
    return RedisStore(client=fake_redis_client)


@pytest.fixture
def mock_embedder():
    embedder = MagicMock(spec=Embedder)
    embedder.embed.return_value = [0.1] * 384
    embedder.dimension = 384
    return embedder


@pytest.fixture
def mock_vector_store():
    store = MagicMock(spec=VectorStore)
    store.search.return_value = []   # default: no hits
    store.upsert.return_value = "mock-uuid"
    store.count.return_value = 0
    return store


@pytest.fixture
def mock_ollama():
    client = MagicMock(spec=OllamaClient)
    client.generate = AsyncMock(return_value="The sky is blue because of Rayleigh scattering.")
    client.is_healthy = AsyncMock(return_value=True)
    return client


@pytest.fixture
def cache_engine(mock_embedder, mock_vector_store, redis_store, mock_ollama):
    return CacheEngine(
        embedder=mock_embedder,
        vector_store=mock_vector_store,
        redis_store=redis_store,
        ollama_client=mock_ollama,
    )


@pytest.fixture
async def test_client(fake_redis_client, cache_engine):
    """AsyncClient with all external deps mocked out."""
    app.state.redis = fake_redis_client

    # Override FastAPI dependencies
    app.dependency_overrides[dependencies.get_cache_engine] = lambda: cache_engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client

    app.dependency_overrides.clear()
