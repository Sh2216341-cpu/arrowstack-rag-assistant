"""Module C: Local embedding generation using Sentence Transformers."""

from __future__ import annotations

import logging
import threading
from typing import Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when loading the embedding model or encoding text fails."""


class EmbedderProtocol(Protocol):
    """Interface shared by real SentenceTransformer embeddings and test doubles."""

    model_name: str

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit length for cosine similarity via dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vectors / norms


class SentenceTransformerEmbedder:
    """Lazy-loading local Sentence Transformers wrapper (CPU-friendly, zero API cost)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model '%s' on device '%s'...", self.model_name, self.device)
                self._model = SentenceTransformer(self.model_name, device=self.device)
                return self._model
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self.model_name}'. "
                    "Ensure 'sentence-transformers' is installed and the model can be downloaded "
                    f"on first run (cached locally afterward). Details: {exc}"
                ) from exc

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate L2-normalized vector embeddings for a batch of texts."""
        if not texts:
            return []

        cleaned = [t.strip() if t and t.strip() else " " for t in texts]
        model = self._load_model()
        try:
            raw = model.encode(
                cleaned,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            arr = _l2_normalize(arr)
            return arr.tolist()
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate an L2-normalized vector embedding for a single user query."""
        if not query or not query.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self.embed_texts([query])[0]
