import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    ScoredPoint,
)
import structlog

from app.config import get_settings

logger = structlog.get_logger(__name__)


class VectorStore:
    """
    Qdrant-backed ANN store for prompt embeddings.

    Design decisions (see docs/adr/001-why-qdrant.md):
    - HNSW index: O(log n) search, tunable recall vs latency via ef/m params
    - Cosine distance: correct for normalised sentence-transformer embeddings
    - Each point payload carries only the cache_key, keeping Qdrant lean —
      the actual LLM response lives in Redis, not here
    """

    HNSW_M = 16          # number of bi-directional links per node
    HNSW_EF_CONSTRUCT = 100   # ef during index build (higher = better recall)
    SEARCH_EF = 64       # ef during search (higher = better recall, slower)

    def __init__(self) -> None:
        settings = get_settings()
        self._client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            timeout=10,
        )
        self._collection = settings.qdrant_collection
        self._dim = settings.embedding_dimension
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist. Idempotent."""
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection in existing:
            logger.info("qdrant_collection_exists", collection=self._collection)
            return

        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=VectorParams(
                size=self._dim,
                distance=Distance.COSINE,
                hnsw_config={
                    "m": self.HNSW_M,
                    "ef_construct": self.HNSW_EF_CONSTRUCT,
                },
            ),
        )
        logger.info("qdrant_collection_created", collection=self._collection)

    def search(
        self,
        vector: list[float],
        top_k: int = 1,
    ) -> list[ScoredPoint]:
        """
        ANN search. Returns up to `top_k` scored points.
        Each point's payload contains {"cache_key": str}.
        """
        results = self._client.search(
            collection_name=self._collection,
            query_vector=vector,
            limit=top_k,
            search_params={"ef": self.SEARCH_EF},
            with_payload=True,
        )
        return results

    def upsert(self, vector: list[float], cache_key: str) -> str:
        """
        Store a vector with its associated Redis cache key.
        Returns the Qdrant point ID.
        """
        point_id = str(uuid.uuid4())
        self._client.upsert(
            collection_name=self._collection,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={"cache_key": cache_key},
                )
            ],
        )
        logger.debug("vector_upserted", point_id=point_id, cache_key=cache_key)
        return point_id

    def delete_all(self) -> None:
        """Flush the entire collection. Used by admin /cache/flush endpoint."""
        self._client.delete_collection(self._collection)
        self._ensure_collection()
        logger.info("qdrant_collection_flushed", collection=self._collection)

    def count(self) -> int:
        """Return total number of vectors stored."""
        return self._client.count(self._collection).count
