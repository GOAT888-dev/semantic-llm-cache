import numpy as np
from sentence_transformers import SentenceTransformer
from functools import lru_cache
import structlog

from app.config import get_settings

logger = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> SentenceTransformer:
    """Load once, reuse forever. lru_cache ensures single instance per process."""
    logger.info("loading_embedding_model", model=model_name)
    model = SentenceTransformer(model_name)
    logger.info("embedding_model_loaded", model=model_name)
    return model


class Embedder:
    """
    Wraps sentence-transformers for prompt embedding.

    Design decisions (see docs/adr/001-embedding-model.md):
    - all-MiniLM-L6-v2: 384 dims, ~80ms on CPU, MIT license
    - Normalised vectors → cosine similarity becomes a dot product (fast)
    - Model loaded once at startup, shared across all requests
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._model = _load_model(settings.embedding_model)
        self._dim = settings.embedding_dimension

    def embed(self, text: str) -> list[float]:
        """
        Embed a single prompt string.
        Returns a unit-normalised vector of length `embedding_dimension`.
        """
        text = text.strip()
        if not text:
            raise ValueError("Cannot embed empty string")

        vector: np.ndarray = self._model.encode(
            text,
            normalize_embeddings=True,   # unit norm → cosine = dot product
            show_progress_bar=False,
        )
        return vector.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch embed — used by the benchmark script."""
        vectors: np.ndarray = self._model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return vectors.tolist()

    @property
    def dimension(self) -> int:
        return self._dim
