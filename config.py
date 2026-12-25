"""Centralized configuration for the Arrowstack RAG Knowledge Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at bootstrap
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _resolve_path(raw: str, default: str) -> Path:
    path = Path(raw or default)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    # Project paths
    project_root: Path = PROJECT_ROOT
    upload_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("UPLOAD_DIR", ""), "data/uploads"))
    vector_store_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("VECTOR_STORE_DIR", ""), "data/vector_store")
    )
    sample_docs_dir: Path = PROJECT_ROOT / "sample_docs"

    # Embedding settings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_device: str = field(default_factory=lambda: os.getenv("EMBEDDING_DEVICE", "cpu"))

    # Chunking settings
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 600))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 100))

    # Vector store settings
    vector_store_backend: str = field(default_factory=lambda: os.getenv("VECTOR_STORE_BACKEND", "chroma").lower())
    collection_name: str = field(default_factory=lambda: os.getenv("COLLECTION_NAME", "arrowstack_knowledge"))

    # Retrieval settings
    top_k: int = field(default_factory=lambda: _get_int("TOP_K", 4))
    min_similarity: float = field(default_factory=lambda: _get_float("MIN_SIMILARITY", 0.30))

    # LLM backend settings
    llm_backend: str = field(default_factory=lambda: os.getenv("LLM_BACKEND", "auto").lower())
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2:1b"))
    transformers_model: str = field(
        default_factory=lambda: os.getenv("TRANSFORMERS_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    )
    transformers_max_new_tokens: int = field(default_factory=lambda: _get_int("TRANSFORMERS_MAX_NEW_TOKENS", 256))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"))

    # Validation & Safety
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")
    max_upload_mb: int = field(default_factory=lambda: _get_int("MAX_UPLOAD_MB", 15))
    max_query_length: int = field(default_factory=lambda: _get_int("MAX_QUERY_LENGTH", 1000))
    min_query_length: int = 2

    # UI settings
    gradio_server_name: str = field(default_factory=lambda: os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"))
    gradio_server_port: int = field(default_factory=lambda: _get_int("GRADIO_SERVER_PORT", 7860))

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a fresh Settings instance and ensure runtime directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
