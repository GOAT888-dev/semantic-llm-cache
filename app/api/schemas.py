from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8192, description="The prompt to send to the LLM")
    namespace: str = Field(default="default", max_length=64, description="Cache namespace for tenant isolation")
    ttl: int | None = Field(default=None, ge=60, le=86400, description="Custom TTL in seconds (60–86400)")


class QueryResponse(BaseModel):
    text: str = Field(..., description="LLM response text")
    model: str = Field(..., description="Model that generated the response")
    cache_hit: bool = Field(..., description="True if response was served from cache")
    similarity_score: float | None = Field(None, description="Cosine similarity score (semantic hits only)")
    latency_ms: float = Field(..., description="Total request latency in milliseconds")
    namespace: str


class CacheStatsResponse(BaseModel):
    vector_count: int = Field(..., description="Number of embeddings stored in Qdrant")
    total_keys: int = Field(..., description="Number of response entries in Redis")
    used_memory_human: str | None
    maxmemory_human: str | None
    similarity_threshold: float


class FlushResponse(BaseModel):
    deleted_keys: int
    namespace: str | None
    message: str


class HealthResponse(BaseModel):
    status: str
    ollama_healthy: bool
    redis_healthy: bool
    qdrant_healthy: bool
