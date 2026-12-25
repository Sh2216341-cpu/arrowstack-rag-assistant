"""Module B: Intelligent text chunking with configurable overlap and metadata."""

from __future__ import annotations

import hashlib
import re

from src.schemas import DocumentChunk, ExtractedDocument


class ChunkingError(Exception):
    """Raised when chunking parameters are invalid."""


def _split_long_segment(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Fallback word/character splitter when a single paragraph exceeds chunk_size."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        # Handle unusually long single tokens (e.g., base64 strings, URLs)
        if len(word) > chunk_size:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = []
                current_len = 0
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, len(word), step):
                part = word[start : start + chunk_size]
                if part:
                    chunks.append(part)
            continue

        added_len = len(word) + (1 if current_words else 0)
        if current_len + added_len > chunk_size and current_words:
            chunks.append(" ".join(current_words))
            # Build overlap from trailing words
            overlap_words: list[str] = []
            overlap_len = 0
            for prev in reversed(current_words):
                add = len(prev) + (1 if overlap_words else 0)
                if overlap_len + add > chunk_overlap and overlap_words:
                    break
                if overlap_len + add <= chunk_overlap:
                    overlap_words.insert(0, prev)
                    overlap_len += add
                else:
                    break
            current_words = overlap_words
            current_len = sum(len(w) for w in current_words) + max(0, len(current_words) - 1)

        current_words.append(word)
        current_len += len(word) + (1 if len(current_words) > 1 else 0)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def _split_into_units(text: str) -> list[str]:
    """Split text into paragraph and sentence units while preserving natural boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= 280:
            units.append(para)
        else:
            # Break long paragraphs at sentence endings while keeping line breaks meaningful
            lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
            for line in lines:
                sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line)
                units.extend(s.strip() for s in sentences if s.strip())
    return units


def split_text(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    if chunk_size < 50:
        raise ChunkingError("chunk_size must be at least 50 characters.")
    if chunk_overlap < 0:
        raise ChunkingError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ChunkingError("chunk_overlap must be strictly smaller than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    units = _split_into_units(cleaned)
    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    def flush() -> None:
        if current_units:
            chunks.append("\n".join(current_units).strip())

    def tail_overlap_units(source_units: list[str]) -> list[str]:
        if chunk_overlap == 0:
            return []
        overlap: list[str] = []
        total = 0
        for unit in reversed(source_units):
            add = len(unit) + (1 if overlap else 0)
            if total + add <= chunk_overlap:
                overlap.insert(0, unit)
                total += add
            else:
                break
        return overlap

    for unit in units:
        if len(unit) > chunk_size:
            flush()
            current_units = []
            current_len = 0
            chunks.extend(_split_long_segment(unit, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
            continue

        added = len(unit) + (1 if current_units else 0)
        if current_len + added > chunk_size and current_units:
            flush()
            overlap_units = tail_overlap_units(current_units)
            current_units = overlap_units
            current_len = sum(len(u) for u in current_units) + max(0, len(current_units) - 1)
            # If overlap + new unit still exceeds chunk_size, drop overlap cleanly
            if current_units and current_len + 1 + len(unit) > chunk_size:
                current_units = []
                current_len = 0

        current_units.append(unit)
        current_len += len(unit) + (1 if len(current_units) > 1 else 0)

    flush()
    return [c for c in chunks if c.strip()]


def make_chunk_id(file_hash: str, page_number: int, chunk_index: int, chunk_text: str) -> str:
    """Create a deterministic chunk ID so re-indexing never inserts duplicates."""
    raw = f"{file_hash[:16]}:p{page_number}:c{chunk_index}:{chunk_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Chunk an ExtractedDocument page-by-page while preserving rich metadata."""
    chunks: list[DocumentChunk] = []
    global_index = 0

    for page in document.pages:
        page_chunks = split_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for text_chunk in page_chunks:
            chunk_id = make_chunk_id(
                file_hash=document.file_hash,
                page_number=page.page_number,
                chunk_index=global_index,
                chunk_text=text_chunk,
            )
            metadata = {
                "source": document.source_name,
                "file_type": document.file_type,
                "file_hash": document.file_hash,
                "page": page.page_number,
                "chunk_index": global_index,
                "char_count": len(text_chunk),
                "ingested_at": document.ingested_at,
            }
            chunks.append(DocumentChunk(chunk_id=chunk_id, text=text_chunk, metadata=metadata))
            global_index += 1

    return chunks
