import pytest
from unittest.mock import MagicMock
from qdrant_client.models import ScoredPoint

from app.cache.engine import CacheEngine


@pytest.mark.asyncio
async def test_cache_miss_calls_ollama(cache_engine, mock_ollama, mock_vector_store):
    """On a cold cache, Ollama should be called and result stored."""
    result = await cache_engine.query("What is gradient descent?")

    assert result.cache_hit is False
    mock_ollama.generate.assert_awaited_once()
    mock_vector_store.upsert.assert_called_once()


@pytest.mark.asyncio
async def test_exact_cache_hit(cache_engine, mock_ollama):
    """Second identical query should hit the exact cache, skipping Ollama."""
    prompt = "What is gradient descent?"
    await cache_engine.query(prompt)
    mock_ollama.generate.reset_mock()

    result = await cache_engine.query(prompt)

    assert result.cache_hit is True
    assert result.similarity_score == 1.0
    mock_ollama.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_semantic_cache_hit(cache_engine, mock_vector_store, mock_ollama, redis_store):
    """A semantically similar prompt above threshold should return cached response."""
    # Pre-populate Redis with a response
    from app.cache.redis_store import make_cache_key
    key = make_cache_key("default", "original prompt")
    await redis_store.set(key, {"text": "cached answer", "model": "llama3.2", "prompt": "original"})

    # Mock ANN search to return a hit above threshold
    hit = MagicMock(spec=ScoredPoint)
    hit.score = 0.95
    hit.payload = {"cache_key": key}
    mock_vector_store.search.return_value = [hit]

    result = await cache_engine.query("slightly different but similar prompt")

    assert result.cache_hit is True
    assert result.similarity_score == 0.95
    assert result.response["text"] == "cached answer"
    mock_ollama.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_below_threshold_calls_ollama(cache_engine, mock_vector_store, mock_ollama):
    """A similarity score below threshold should NOT be treated as a hit."""
    hit = MagicMock(spec=ScoredPoint)
    hit.score = 0.75   # below default 0.92
    hit.payload = {"cache_key": "default:somehash"}
    mock_vector_store.search.return_value = [hit]

    result = await cache_engine.query("a very different question")

    assert result.cache_hit is False
    mock_ollama.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_namespace_isolation(cache_engine, mock_ollama):
    """Same prompt in different namespaces should not share cache."""
    prompt = "What is a transformer?"
    await cache_engine.query(prompt, namespace="tenant_a")
    mock_ollama.generate.reset_mock()

    result = await cache_engine.query(prompt, namespace="tenant_b")

    assert result.cache_hit is False
    mock_ollama.generate.assert_awaited_once()
