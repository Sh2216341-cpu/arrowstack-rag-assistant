"""Module D: Persistent local vector database (ChromaDB primary + SQLite/NumPy fallback)."""

from __future__ import annotations

import json
import logging
import sqlite3
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from src.schemas import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when vector storage or similarity search fails."""


class BaseVectorStore(ABC):
    """Common interface so ChromaDB and SQLite+NumPy are interchangeable."""

    backend_name: str

    @abstractmethod
    def has_document_hash(self, file_hash: str) -> bool: ...

    @abstractmethod
    def add_chunks(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> int: ...

    @abstractmethod
    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 4,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]: ...

    @abstractmethod
    def list_documents(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def delete_document(self, source_name: str) -> int: ...

    @abstractmethod
    def clear(self) -> None: ...

    @abstractmethod
    def count(self) -> int: ...


class SQLiteNumpyVectorStore(BaseVectorStore):
    """Zero-dependency persistent vector store backed by SQLite + exact NumPy cosine search.

    Useful both as a rock-solid fallback on bleeding-edge Python versions (e.g., Python 3.15)
    where compiled vector DB wheels may not be available yet, and for fast unit tests.
    """

    backend_name = "sqlite-numpy"

    def __init__(self, persist_dir: str | Path, collection_name: str = "arrowstack_knowledge") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in collection_name)
        self.db_path = self.persist_dir / f"{safe_name}.db"
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file_hash ON chunks(file_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
            conn.commit()

    def has_document_hash(self, file_hash: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM chunks WHERE file_hash = ? LIMIT 1", (file_hash,)).fetchone()
            return row is not None

    def add_chunks(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Mismatch between number of chunks and embeddings.")
        if not chunks:
            return 0

        added = 0
        with self._connect() as conn:
            for chunk, emb in zip(chunks, embeddings):
                vec = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec = vec / norm

                meta = chunk.metadata
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO chunks
                    (chunk_id, text, embedding, dim, source, file_hash, page, chunk_index, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.text,
                        vec.tobytes(),
                        int(vec.shape[0]),
                        str(meta.get("source", "unknown")),
                        str(meta.get("file_hash", "")),
                        int(meta.get("page", 1)),
                        int(meta.get("chunk_index", 0)),
                        json.dumps(meta),
                    ),
                )
                added += cursor.rowcount
            conn.commit()
        return added

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 4,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []

        qvec = np.asarray(query_embedding, dtype=np.float32)
        qnorm = float(np.linalg.norm(qvec))
        if qnorm == 0.0:
            return []
        qvec = qvec / qnorm

        with self._connect() as conn:
            if source_filter:
                rows = conn.execute("SELECT * FROM chunks WHERE source = ?", (source_filter,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM chunks").fetchall()

        if not rows:
            return []

        dim = int(qvec.shape[0])
        valid_rows = [r for r in rows if int(r["dim"]) == dim]
        if not valid_rows:
            raise VectorStoreError(
                f"Embedding dimension mismatch: query has {dim} dims, stored vectors have different dims. "
                "Clear the vector store after changing the embedding model."
            )

        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in valid_rows])
        scores = matrix @ qvec  # Cosine similarity since vectors are unit-normalized
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            row = valid_rows[int(idx)]
            score = float(max(0.0, min(1.0, scores[int(idx)])))
            metadata = json.loads(row["metadata_json"])
            results.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    text=row["text"],
                    score=round(score, 4),
                    source=row["source"],
                    page=int(row["page"]),
                    chunk_index=int(row["chunk_index"]),
                    file_hash=row["file_hash"],
                    metadata=metadata,
                )
            )
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, file_hash, COUNT(*) AS chunk_count, MAX(page) AS pages
                FROM chunks
                GROUP BY source, file_hash
                ORDER BY source ASC
                """
            ).fetchall()
        return [
            {
                "source": row["source"],
                "file_hash": row["file_hash"],
                "chunk_count": int(row["chunk_count"]),
                "pages": int(row["pages"]),
            }
            for row in rows
        ]

    def delete_document(self, source_name: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM chunks WHERE source = ?", (source_name,))
            conn.commit()
            return cursor.rowcount

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks")
            conn.commit()

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"])


class ChromaVectorStore(BaseVectorStore):
    """Persistent ChromaDB vector store with cosine similarity and deduplication."""

    backend_name = "chromadb"

    def __init__(self, persist_dir: str | Path, collection_name: str = "arrowstack_knowledge") -> None:
        import chromadb  # Raises ImportError if chromadb is unavailable on this Python version

        self.persist_dir = Path(persist_dir) / "chroma_db"
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def has_document_hash(self, file_hash: str) -> bool:
        existing = self._collection.get(where={"file_hash": file_hash}, limit=1)
        return bool(existing and existing.get("ids"))

    def add_chunks(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Mismatch between number of chunks and embeddings.")
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        existing = self._collection.get(ids=ids)
        existing_ids = set(existing.get("ids", [])) if existing else set()

        new_ids, new_docs, new_metas, new_embs = [], [], [], []
        for chunk, emb in zip(chunks, embeddings):
            if chunk.chunk_id in existing_ids:
                continue
            new_ids.append(chunk.chunk_id)
            new_docs.append(chunk.text)
            new_metas.append(chunk.metadata)
            new_embs.append(list(emb))

        if not new_ids:
            return 0

        self._collection.add(
            ids=new_ids,
            documents=new_docs,
            metadatas=new_metas,
            embeddings=new_embs,
        )
        return len(new_ids)

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 4,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or self.count() == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [list(query_embedding)],
            "n_results": min(top_k, self.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if source_filter:
            kwargs["where"] = {"source": source_filter}

        raw = self._collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            meta_dict = dict(meta or {})
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc,
                    score=round(score, 4),
                    source=str(meta_dict.get("source", "unknown")),
                    page=int(meta_dict.get("page", 1)),
                    chunk_index=int(meta_dict.get("chunk_index", 0)),
                    file_hash=str(meta_dict.get("file_hash", "")),
                    metadata=meta_dict,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        raw = self._collection.get(include=["metadatas"])
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for meta in raw.get("metadatas") or []:
            source = str(meta.get("source", "unknown"))
            file_hash = str(meta.get("file_hash", ""))
            page = int(meta.get("page", 1))
            key = (source, file_hash)
            if key not in grouped:
                grouped[key] = {"source": source, "file_hash": file_hash, "chunk_count": 0, "pages": page}
            grouped[key]["chunk_count"] += 1
            grouped[key]["pages"] = max(grouped[key]["pages"], page)
        return sorted(grouped.values(), key=lambda d: d["source"])

    def delete_document(self, source_name: str) -> int:
        existing = self._collection.get(where={"source": source_name})
        ids = existing.get("ids", []) if existing else []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def clear(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self._collection.count())


def create_vector_store(
    persist_dir: str | Path,
    collection_name: str = "arrowstack_knowledge",
    preferred_backend: str = "chroma",
) -> BaseVectorStore:
    """Instantiate ChromaDB if preferred and available, else fall back to SQLite+NumPy."""
    pref = preferred_backend.lower().strip()
    if pref == "chroma":
        try:
            store = ChromaVectorStore(persist_dir=persist_dir, collection_name=collection_name)
            logger.info("Using ChromaDB vector store at %s", store.persist_dir)
            return store
        except Exception as exc:
            logger.warning("ChromaDB unavailable (%s). Falling back to SQLite+NumPy vector store.", exc)

    store = SQLiteNumpyVectorStore(persist_dir=persist_dir, collection_name=collection_name)
    logger.info("Using SQLite+NumPy vector store at %s", store.db_path)
    return store
