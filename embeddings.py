"""Lightweight embeddings for Render Free (512 MB RAM) — zero PyTorch required.

Primary: Google Gemini Embedding API ('gemini-embedding-001', header auth).
Fallback: Pure-NumPy word + char n-gram signed hashing embedder (<5 MB RAM).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Protocol, Sequence

import httpx
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class EmbedderProtocol(Protocol):
    model_name: str

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vectors / norms


class LightweightHashEmbedder:
    """Zero-RAM, zero-API-key signed hashing embedder (word + char n-grams)."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.model_name = f"local-hash-{dim}"

    def _features(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        feats: list[str] = []
        for tok in tokens:
            feats.append(f"w:{tok}")
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    feats.append(f"c:{tok[i:i+3]}")
        for i in range(len(tokens) - 1):
            feats.append(f"b:{tokens[i]}_{tokens[i+1]}")
        return feats

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in self._features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if (val & 1) == 0 else -1.0
            vec[idx] += sign
        return vec

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        mat = np.vstack([self._encode_one(t) for t in texts])
        return _l2_normalize(mat).astype(np.float32).tolist()

    def embed_query(self, query: str) -> list[float]:
        if not query or not query.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self.embed_texts([query])[0]


class GeminiEmbedder:
    """Google Gemini Embedding REST API wrapper using x-goog-api-key header."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dim: int = 768,
        batch_size: int = 50,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.timeout = timeout
        self.model_name = f"gemini:{model}"

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _embed_batch(self, batch: Sequence[str]) -> list[list[float]]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchEmbedContents"
        requests_payload = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": (t.strip() or " ")}]},
                "outputDimensionality": self.output_dim,
            }
            for t in batch
        ]
        resp = httpx.post(url, headers=self._headers(), json={"requests": requests_payload}, timeout=self.timeout)
        if resp.status_code >= 400:
            err_msg = ""
            try:
                err_msg = str(resp.json().get("error", {}).get("message", ""))
            except Exception:
                err_msg = resp.reason_phrase
            raise EmbeddingError(f"Gemini embedding HTTP {resp.status_code}: {err_msg}")
        data = resp.json()
        raw = [item["values"] for item in data.get("embeddings", [])]
        if len(raw) != len(batch):
            raise EmbeddingError("Unexpected number of embeddings returned by Gemini API.")
        arr = np.asarray(raw, dtype=np.float32)
        return _l2_normalize(arr).tolist()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            all_vecs.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return all_vecs

    def embed_query(self, query: str) -> list[float]:
        if not query or not query.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent"
        payload = {
            "content": {"parts": [{"text": query.strip()}]},
            "outputDimensionality": self.output_dim,
        }
        resp = httpx.post(url, headers=self._headers(), json=payload, timeout=self.timeout)
        if resp.status_code >= 400:
            err_msg = ""
            try:
                err_msg = str(resp.json().get("error", {}).get("message", ""))
            except Exception:
                err_msg = resp.reason_phrase
            raise EmbeddingError(f"Gemini query embedding HTTP {resp.status_code}: {err_msg}")
        vec = np.asarray([resp.json()["embedding"]["values"]], dtype=np.float32)
        return _l2_normalize(vec)[0].tolist()


def SentenceTransformerEmbedder(model_name: str = "", device: str = "cpu", batch_size: int = 32):
    """Factory compatible with src.pipeline: prefers Gemini embeddings, else local hash embedder."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    embed_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    if api_key:
        logger.info("Using Gemini embeddings (%s, 768 dims) — zero PyTorch RAM overhead.", embed_model)
        return GeminiEmbedder(api_key=api_key, model=embed_model, output_dim=768)
    logger.warning("GEMINI_API_KEY not set. Using lightweight local-hash-768 embedder.")
    return LightweightHashEmbedder(dim=768)
