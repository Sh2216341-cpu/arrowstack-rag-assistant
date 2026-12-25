"""Module E: Semantic retrieval and citation formatting."""

from __future__ import annotations

from src.embeddings import EmbedderProtocol
from src.schemas import Citation, RetrievedChunk
from src.vector_store import BaseVectorStore


class Retriever:
    """Retrieves top-k relevant chunks above a similarity threshold and builds citations."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        vector_store: BaseVectorStore,
        top_k: int = 4,
        min_similarity: float = 0.30,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = max(1, top_k)
        self.min_similarity = max(0.0, min(1.0, min_similarity))

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search vector store and return chunks meeting the similarity threshold."""
        k = max(1, self.top_k if top_k is None else top_k)
        threshold = self.min_similarity if min_similarity is None else max(0.0, min(1.0, min_similarity))

        if self.vector_store.count() == 0:
            return []

        query_embedding = self.embedder.embed_query(query)
        candidates = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k,
            source_filter=source_filter,
        )

        # Keep chunks clearing threshold while guarding against duplicate text excerpts
        seen_texts: set[str] = set()
        filtered: list[RetrievedChunk] = []
        for chunk in candidates:
            if chunk.score < threshold:
                continue
            normalized = " ".join(chunk.text.lower().split())
            if normalized in seen_texts:
                continue
            seen_texts.add(normalized)
            filtered.append(chunk)

        return filtered


def build_citations(chunks: list[RetrievedChunk], max_excerpt_chars: int = 240) -> list[Citation]:
    """Convert retrieved chunks into numbered Citation objects for UI and output validation."""
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        compact = " ".join(chunk.text.split())
        if len(compact) > max_excerpt_chars:
            excerpt = compact[: max_excerpt_chars - 3].rstrip() + "..."
        else:
            excerpt = compact
        citations.append(
            Citation(
                source_id=idx,
                source=chunk.source,
                page=chunk.page,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
                excerpt=excerpt,
            )
        )
    return citations


def classify_confidence(top_score: float) -> str:
    """Map top cosine similarity score to a beginner-friendly confidence label."""
    if top_score >= 0.65:
        return "high"
    if top_score >= 0.45:
        return "medium"
    if top_score > 0.0:
        return "low"
    return "none"
