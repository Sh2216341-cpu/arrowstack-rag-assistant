"""Pydantic data models shared across the RAG pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentPage(BaseModel):
    """A single extracted page (or whole TXT file as page 1)."""

    page_number: int = Field(ge=1)
    text: str


class ExtractedDocument(BaseModel):
    """Validated and extracted document content with fingerprint metadata."""

    source_name: str
    file_path: str
    file_type: str  # ".pdf" or ".txt"
    file_hash: str
    size_bytes: int = Field(ge=1)
    page_count: int = Field(ge=1)
    pages: list[DocumentPage]
    char_count: int = Field(ge=1)
    ingested_at: str = Field(default_factory=utc_now_iso)


class DocumentChunk(BaseModel):
    """A chunk of text ready for embedding and vector storage."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


class RetrievedChunk(BaseModel):
    """A chunk returned by semantic similarity search with its relevance score."""

    chunk_id: str
    text: str
    score: float = Field(ge=0.0, le=1.0)
    source: str
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    file_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """A structured citation referencing a retrieved document chunk."""

    source_id: int = Field(ge=1)
    source: str
    page: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str


class SafetyCheckResult(BaseModel):
    """Result of input validation and prompt-injection screening."""

    is_safe: bool
    sanitized_text: str
    flags: list[str] = Field(default_factory=list)
    reason: Optional[str] = None


class RAGAnswer(BaseModel):
    """Validated structured response returned by the RAG assistant."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    abstained: bool = False
    backend_used: str
    safety_flags: list[str] = Field(default_factory=list)
    confidence_label: str = "low"  # "high", "medium", "low", "none"
    top_score: float = Field(default=0.0, ge=0.0, le=1.0)
    refusal_reason: Optional[str] = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class IngestionResult(BaseModel):
    """Status summary returned after attempting to ingest one document."""

    source_name: str
    status: str  # "indexed", "duplicate", "failed"
    chunks_added: int = 0
    page_count: int = 0
    file_hash: Optional[str] = None
    message: str
    error: Optional[str] = None
