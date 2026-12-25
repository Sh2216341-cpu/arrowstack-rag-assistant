"""Orchestrates the full Arrowstack RAG Knowledge Assistant pipeline."""

from __future__ import annotations

import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from src.chunking import chunk_document
from src.config import Settings, get_settings
from src.embeddings import EmbedderProtocol, SentenceTransformerEmbedder
from src.generation import BaseGenerator, ExtractiveGenerator, create_generator
from src.ingestion import IngestionError, ingest_document
from src.retrieval import Retriever, build_citations, classify_confidence
from src.safety import (
    build_safe_context_block,
    validate_and_ground_citations,
    validate_query,
    validate_rag_answer,
)
from src.schemas import IngestionResult, RAGAnswer
from src.vector_store import BaseVectorStore, create_vector_store

logger = logging.getLogger(__name__)

_SUMMARY_QUERY_RE = re.compile(
    r"\b(summar(y|ize|ise)|overview|what\s+is\s+(this|the)\s+(pdf|doc|document|file)\s+about|"
    r"explain\s+(this|the)\s+(pdf|doc|document|file)|key\s+(points|highlights|takeaways)|"
    r"main\s+(topics?|points?|ideas?)|contents?\s+of\s+(this|the)\s+(pdf|doc|document|file))\b",
    re.I,
)


def _is_summary_query(query: str) -> bool:
    return bool(_SUMMARY_QUERY_RE.search(query))


class RAGPipeline:
    """High-level facade connecting ingestion, chunking, embeddings, storage, safety, and generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbedderProtocol | None = None,
        vector_store: BaseVectorStore | None = None,
        generator: BaseGenerator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()

        self.embedder = embedder or SentenceTransformerEmbedder(
            model_name=self.settings.embedding_model,
            device=self.settings.embedding_device,
        )
        self.vector_store = vector_store or create_vector_store(
            persist_dir=self.settings.vector_store_dir,
            collection_name=self.settings.collection_name,
            preferred_backend=self.settings.vector_store_backend,
        )
        self.retriever = Retriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            top_k=self.settings.top_k,
            min_similarity=self.settings.min_similarity,
        )
        self.generator = generator or create_generator(self.settings)
        self.fallback_generator = ExtractiveGenerator(min_top_score=self.settings.min_similarity)

    def ingest_file(
        self,
        file_path: str | Path,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        copy_to_uploads: bool = False,
        source_name: str | None = None,
    ) -> IngestionResult:
        """Validate, extract, chunk, embed, and store a single PDF or TXT file."""
        src = Path(file_path)
        display_name = source_name or src.name
        c_size = self.settings.chunk_size if chunk_size is None else chunk_size
        c_overlap = self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap

        try:
            doc = ingest_document(
                src,
                allowed_extensions=self.settings.allowed_extensions,
                max_upload_mb=self.settings.max_upload_mb,
                source_name=display_name,
            )

            # Avoid duplicate ingestion by SHA-256 fingerprint
            if self.vector_store.has_document_hash(doc.file_hash):
                return IngestionResult(
                    source_name=display_name,
                    status="duplicate",
                    chunks_added=0,
                    page_count=doc.page_count,
                    file_hash=doc.file_hash,
                    message=f"'{display_name}' is already indexed (identical content detected). Skipped duplicate.",
                )

            if copy_to_uploads:
                dest = self.settings.upload_dir / display_name
                if src.resolve() != dest.resolve():
                    shutil.copy2(src, dest)

            chunks = chunk_document(doc, chunk_size=c_size, chunk_overlap=c_overlap)
            if not chunks:
                return IngestionResult(
                    source_name=display_name,
                    status="failed",
                    message=f"No text chunks could be created from '{display_name}'.",
                    error="empty_chunks",
                )

            embeddings = self.embedder.embed_texts([c.text for c in chunks])
            added = self.vector_store.add_chunks(chunks, embeddings)

            return IngestionResult(
                source_name=display_name,
                status="indexed",
                chunks_added=added,
                page_count=doc.page_count,
                file_hash=doc.file_hash,
                message=f"Indexed '{display_name}' ({doc.page_count} page(s), {added} chunk(s)).",
            )
        except IngestionError as exc:
            return IngestionResult(
                source_name=display_name,
                status="failed",
                message=f"Validation/extraction failed for '{display_name}': {exc}",
                error=str(exc),
            )
        except Exception as exc:
            logger.exception("Unexpected error ingesting '%s'", display_name)
            return IngestionResult(
                source_name=display_name,
                status="failed",
                message=f"Failed to index '{display_name}': {exc}",
                error=str(exc),
            )

    def ingest_files(
        self,
        file_paths: Iterable[str | Path],
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        copy_to_uploads: bool = False,
    ) -> list[IngestionResult]:
        """Ingest multiple documents sequentially and return per-file results."""
        return [
            self.ingest_file(
                path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                copy_to_uploads=copy_to_uploads,
            )
            for path in file_paths
        ]

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        source_filter: str | None = None,
        backend_override: Optional[str] = None,
    ) -> RAGAnswer:
        """Execute the safe, grounded RAG query pipeline end-to-end."""
        start = time.perf_counter()

        # 1. Input validation & prompt-injection check
        check = validate_query(
            query,
            min_length=self.settings.min_query_length,
            max_length=self.settings.max_query_length,
        )
        if not check.is_safe:
            return validate_rag_answer(
                RAGAnswer(
                    query=query if isinstance(query, str) else "",
                    answer=check.reason or "Invalid question.",
                    citations=[],
                    grounded=False,
                    abstained=True,
                    backend_used="safety-guard",
                    safety_flags=check.flags,
                    confidence_label="none",
                    top_score=0.0,
                    refusal_reason=check.reason,
                    latency_ms=round((time.perf_counter() - start) * 1000, 1),
                )
            )

        clean_query = check.sanitized_text

        # 2. Check if knowledge base has any documents
        if self.vector_store.count() == 0:
            msg = "No documents are indexed yet. Please upload a PDF or TXT file (or load the sample docs) first."
            return validate_rag_answer(
                RAGAnswer(
                    query=clean_query,
                    answer=msg,
                    citations=[],
                    grounded=False,
                    abstained=True,
                    backend_used="retrieval-gate",
                    safety_flags=[],
                    confidence_label="none",
                    top_score=0.0,
                    refusal_reason="empty_knowledge_base",
                    latency_ms=round((time.perf_counter() - start) * 1000, 1),
                )
            )

        # 3. Semantic retrieval with similarity threshold gating
        # For broad meta-questions like "summarize this PDF", pull representative chunks directly
        is_summary = _is_summary_query(clean_query)
        if is_summary:
            # Grab up to 8 representative chunks (prefers semantic + opening chunks)
            try:
                retrieved = self.retriever.retrieve(
                    query=clean_query,
                    top_k=max(top_k or self.settings.top_k, 8),
                    min_similarity=0.0,
                    source_filter=source_filter,
                )
            except Exception as exc:
                retrieved = []
            # If the user asks a generic summary query, include a clear cue for the LLM
            llm_query = f"Summarize the key facts and purpose of the provided document excerpts ({clean_query})."
        else:
            llm_query = clean_query
            try:
                retrieved = self.retriever.retrieve(
                    query=clean_query,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    source_filter=source_filter,
                )
            except Exception as exc:
                logger.exception("Retrieval error")
                return validate_rag_answer(
                    RAGAnswer(
                        query=clean_query,
                        answer=f"An error occurred while searching the knowledge base: {exc}",
                        citations=[],
                        grounded=False,
                        abstained=True,
                        backend_used="retrieval-error",
                        safety_flags=["retrieval_error"],
                        confidence_label="none",
                        top_score=0.0,
                        refusal_reason=str(exc),
                        latency_ms=round((time.perf_counter() - start) * 1000, 1),
                    )
                )

        if not retrieved:
            indexed_names = [d["source"] for d in self.list_documents()]
            shown = ", ".join(f"'{n}'" for n in indexed_names[:5]) if indexed_names else "none"
            msg = (
                f"I could not find relevant information for that question in the currently indexed document(s): {shown}. "
                "Make sure the right PDF/TXT is indexed (check the table on the left), try using specific keywords "
                "from the document, or lower the similarity threshold."
            )
            return validate_rag_answer(
                RAGAnswer(
                    query=clean_query,
                    answer=msg,
                    citations=[],
                    grounded=True,
                    abstained=True,
                    backend_used="retrieval-gate",
                    safety_flags=[],
                    confidence_label="none",
                    top_score=0.0,
                    refusal_reason="below_similarity_threshold",
                    latency_ms=round((time.perf_counter() - start) * 1000, 1),
                )
            )

        # 4. Build sanitized untrusted-data context block and numbered citations
        context_block, ctx_flags = build_safe_context_block(retrieved)
        all_citations = build_citations(retrieved)
        top_score = retrieved[0].score
        confidence = classify_confidence(top_score)

        # 5. Generate strictly grounded answer (with safe fallback on backend failure)
        active_generator = (
            create_generator(self.settings, preferred_backend=backend_override)
            if backend_override
            else self.generator
        )

        def _summary_extractive() -> "GenerationOutput":
            from src.generation import GenerationOutput

            bullets = []
            for idx, chunk in enumerate(retrieved[:4], start=1):
                excerpt = " ".join(chunk.text.split())
                if len(excerpt) > 260:
                    excerpt = excerpt[:257].rstrip() + "..."
                bullets.append(f"- {excerpt} [Source {idx}]")
            return GenerationOutput(
                text="Here is a grounded overview based on the indexed document(s):\n\n" + "\n".join(bullets),
                abstained=False,
                backend_name=self.fallback_generator.backend_name,
            )

        gen_flags: list[str] = list(ctx_flags)
        if is_summary and isinstance(active_generator, ExtractiveGenerator):
            gen_out = _summary_extractive()
        else:
            try:
                gen_out = active_generator.generate(
                    query=llm_query,
                    context_block=context_block,
                    chunks=retrieved,
                    citations=all_citations,
                )
            except Exception as exc:
                logger.warning("Primary generator '%s' failed (%s). Falling back to extractive mode.", active_generator.backend_name, exc)
                gen_flags.append(f"generator_fallback:{active_generator.backend_name}")
                if is_summary:
                    gen_out = _summary_extractive()
                else:
                    gen_out = self.fallback_generator.generate(
                        query=clean_query,
                        context_block=context_block,
                        chunks=retrieved,
                        citations=all_citations,
                    )

        # 6. Validate inline citations and output structure
        final_text, verified_citations, cite_flags = validate_and_ground_citations(
            answer_text=gen_out.text,
            available_citations=all_citations,
            abstained=gen_out.abstained,
        )
        gen_flags.extend(cite_flags)

        result = RAGAnswer(
            query=clean_query,
            answer=final_text,
            citations=verified_citations,
            grounded=True,
            abstained=gen_out.abstained,
            backend_used=gen_out.backend_name,
            safety_flags=gen_flags,
            confidence_label=confidence if not gen_out.abstained else "none",
            top_score=top_score,
            refusal_reason="insufficient_evidence" if gen_out.abstained else None,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        return validate_rag_answer(result)

    def list_documents(self) -> list[dict[str, Any]]:
        return self.vector_store.list_documents()

    def delete_document(self, source_name: str) -> int:
        return self.vector_store.delete_document(source_name)

    def clear_knowledge_base(self) -> None:
        self.vector_store.clear()

    def load_sample_documents(self) -> list[IngestionResult]:
        """Ingest all supported files inside sample_docs/."""
        if not self.settings.sample_docs_dir.exists():
            return []
        files = sorted(
            p
            for p in self.settings.sample_docs_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.settings.allowed_extensions
        )
        return self.ingest_files(files)

    def get_status(self) -> dict[str, Any]:
        docs = self.list_documents()
        return {
            "documents_indexed": len(docs),
            "chunks_indexed": self.vector_store.count(),
            "vector_store_backend": self.vector_store.backend_name,
            "embedding_model": self.settings.embedding_model,
            "llm_backend": self.generator.backend_name,
            "top_k": self.settings.top_k,
            "min_similarity": self.settings.min_similarity,
        }
