"""Module A: Document validation and text extraction for PDF and TXT files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

from src.schemas import DocumentPage, ExtractedDocument


class IngestionError(Exception):
    """Raised when a document fails validation or text extraction."""


def compute_file_hash(file_path: Path) -> str:
    """Compute a SHA-256 hex digest for deduplication."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


def clean_extracted_text(text: str) -> str:
    """Normalize line breaks, strip control chars, and collapse excess whitespace."""
    if not text:
        return ""
    # Replace Windows/Mac line endings and remove null/unprintable control chars (keep \n and \t)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse trailing spaces on lines and 3+ blank lines
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse excessive inline spaces while keeping newlines
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def validate_file(
    file_path: str | Path,
    allowed_extensions: Iterable[str] = (".pdf", ".txt"),
    max_upload_mb: int = 15,
) -> Path:
    """Validate existence, type, size, and non-empty status of a document."""
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise IngestionError(f"File not found: {path.name}")

    allowed = {ext.lower() for ext in allowed_extensions}
    ext = path.suffix.lower()
    if ext not in allowed:
        supported = ", ".join(sorted(allowed))
        raise IngestionError(f"Unsupported file type '{ext or 'none'}'. Allowed types: {supported}.")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise IngestionError(f"File '{path.name}' is empty (0 bytes).")

    max_bytes = max_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise IngestionError(f"File '{path.name}' is {size_mb:.1f} MB, exceeding the {max_upload_mb} MB limit.")

    return path


def _extract_txt(path: Path) -> list[DocumentPage]:
    """Read a TXT file using UTF-8 with graceful fallback encodings."""
    raw_bytes = path.read_bytes()
    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise IngestionError(f"Could not decode text file '{path.name}'.")

    cleaned = clean_extracted_text(decoded)
    if not cleaned:
        raise IngestionError(f"File '{path.name}' contains no readable text.")

    return [DocumentPage(page_number=1, text=cleaned)]


def _extract_pdf(path: Path) -> list[DocumentPage]:
    """Extract text page-by-page from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise IngestionError("PDF support requires 'pypdf'. Install it with: pip install pypdf") from exc

    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise IngestionError(f"PDF '{path.name}' appears corrupted or invalid: {exc}") from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise IngestionError(f"Failed to open PDF '{path.name}': {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if decrypted == 0:
                raise IngestionError(f"PDF '{path.name}' is password-protected and cannot be read.")
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(f"PDF '{path.name}' is encrypted and could not be decrypted.") from exc

    if len(reader.pages) == 0:
        raise IngestionError(f"PDF '{path.name}' has no pages.")

    pages: list[DocumentPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise IngestionError(f"Failed extracting text from page {idx} of '{path.name}': {exc}") from exc

        cleaned = clean_extracted_text(raw_text)
        if cleaned:
            pages.append(DocumentPage(page_number=idx, text=cleaned))

    if not pages:
        raise IngestionError(
            f"No selectable text was found in '{path.name}'. "
            "If this is a scanned/image-only PDF, OCR preprocessing is required."
        )

    return pages


def ingest_document(
    file_path: str | Path,
    allowed_extensions: Iterable[str] = (".pdf", ".txt"),
    max_upload_mb: int = 15,
    source_name: str | None = None,
) -> ExtractedDocument:
    """Validate a PDF or TXT file and extract structured text with metadata."""
    path = validate_file(file_path, allowed_extensions=allowed_extensions, max_upload_mb=max_upload_mb)
    ext = path.suffix.lower()

    if ext == ".txt":
        pages = _extract_txt(path)
    elif ext == ".pdf":
        pages = _extract_pdf(path)
    else:  # pragma: no cover - already guarded by validate_file
        raise IngestionError(f"Unsupported file extension: {ext}")

    file_hash = compute_file_hash(path)
    char_count = sum(len(p.text) for p in pages)
    display_name = source_name or path.name

    return ExtractedDocument(
        source_name=display_name,
        file_path=str(path.resolve()),
        file_type=ext,
        file_hash=file_hash,
        size_bytes=path.stat().st_size,
        page_count=len(pages),
        pages=pages,
        char_count=char_count,
    )
