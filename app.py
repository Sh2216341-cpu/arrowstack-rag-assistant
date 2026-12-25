"""Render.com Free Tier (512 MB RAM) entry point for Arrowstack RAG Knowledge Assistant."""

from __future__ import annotations

import logging
import os
from typing import Any

import gradio as gr

from src.config import get_settings
from src.embeddings import GeminiEmbedder
from src.generation import GeminiGenerator
from src.pipeline import RAGPipeline
from src.schemas import RAGAnswer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

settings = get_settings()
pipeline = RAGPipeline(settings=settings)

# Pre-index sample docs on boot so visitors can test immediately
if pipeline.vector_store.count() == 0:
    try:
        logger.info("Auto-loading sample Arrowstack documents on startup...")
        pipeline.load_sample_documents()
    except Exception as exc:
        logger.warning("Could not auto-load sample docs on startup: %s", exc)


def _format_docs_table() -> str:
    docs = pipeline.list_documents()
    if not docs:
        return "_No documents indexed yet. Upload PDF/TXT files or click **Load Sample Docs**._"
    lines = ["| Document | Pages | Chunks | Hash |", "|---|---:|---:|---|"]
    for doc in docs:
        short_name = doc["source"]
        if len(short_name) > 28:
            short_name = short_name[:25] + "..."
        lines.append(
            f"| `{short_name}` | {doc['pages']} | {doc['chunk_count']} | `{doc['file_hash'][:8]}` |"
        )
    return "\n".join(lines)


def _format_status_badge() -> str:
    status = pipeline.get_status()
    return (
        f"**Documents:** {status['documents_indexed']} | "
        f"**Chunks:** {status['chunks_indexed']} | "
        f"**Embed:** `{status['embedding_model']}` | "
        f"**LLM:** `{status['llm_backend']}`"
    )


def _format_citations_markdown(answer: RAGAnswer) -> str:
    lines = [
        f"**Status:** {'Abstained (not found / blocked)' if answer.abstained else 'Grounded answer'} | "
        f"**Confidence:** `{answer.confidence_label}` | "
        f"**Top Similarity:** `{answer.top_score:.3f}` | "
        f"**Backend:** `{answer.backend_used}` | "
        f"**Latency:** `{answer.latency_ms:.0f} ms`"
    ]
    if answer.safety_flags:
        lines.append(f"**Safety / Validation Flags:** {', '.join(f'`{f}`' for f in answer.safety_flags)}")
    lines.append("")
    if not answer.citations:
        lines.append("_No source citations were attached to this response._")
        return "\n".join(lines)
    for cite in answer.citations:
        lines.append(
            f"**[Source {cite.source_id}]** `{cite.source}` (Page {cite.page}, Chunk #{cite.chunk_index}, "
            f"Score: `{cite.score:.3f}`)\n> {cite.excerpt}\n"
        )
    return "\n".join(lines)


def _source_dropdown_choices() -> list[str]:
    return ["All Documents"] + [d["source"] for d in pipeline.list_documents()]


def handle_upload(files: Any, chunk_size: int, chunk_overlap: int):
    if not files:
        return (
            "Please choose one or more PDF or TXT files first.",
            _format_docs_table(),
            _format_status_badge(),
            gr.update(choices=_source_dropdown_choices(), value="All Documents"),
            gr.update(choices=[d["source"] for d in pipeline.list_documents()], value=None),
        )
    paths = files if isinstance(files, list) else [files]
    messages: list[str] = []
    for item in paths:
        file_path = item.name if hasattr(item, "name") else str(item)
        res = pipeline.ingest_file(
            file_path,
            chunk_size=int(chunk_size),
            chunk_overlap=int(chunk_overlap),
            copy_to_uploads=True,
        )
        icon = {"indexed": "OK", "duplicate": "SKIP", "failed": "ERR"}.get(res.status, "INFO")
        messages.append(f"[{icon}] {res.message}")
    doc_names = [d["source"] for d in pipeline.list_documents()]
    return (
        "\n".join(messages),
        _format_docs_table(),
        _format_status_badge(),
        gr.update(choices=["All Documents"] + doc_names, value="All Documents"),
        gr.update(choices=doc_names, value=doc_names[0] if doc_names else None),
    )


def handle_load_samples():
    results = pipeline.load_sample_documents()
    if not results:
        msg = "No sample documents found in sample_docs/."
    else:
        msg = "\n".join(
            f"[{'OK' if r.status == 'indexed' else 'SKIP' if r.status == 'duplicate' else 'ERR'}] {r.message}"
            for r in results
        )
    doc_names = [d["source"] for d in pipeline.list_documents()]
    return (
        msg,
        _format_docs_table(),
        _format_status_badge(),
        gr.update(choices=["All Documents"] + doc_names, value="All Documents"),
        gr.update(choices=doc_names, value=doc_names[0] if doc_names else None),
    )


def handle_delete_doc(source_name: str | None):
    if not source_name:
        return (
            "Select a document to delete first.",
            _format_docs_table(),
            _format_status_badge(),
            gr.update(choices=_source_dropdown_choices(), value="All Documents"),
            gr.update(choices=[d["source"] for d in pipeline.list_documents()], value=None),
        )
    deleted = pipeline.delete_document(source_name)
    doc_names = [d["source"] for d in pipeline.list_documents()]
    return (
        f"Removed `{source_name}` ({deleted} chunk(s) deleted).",
        _format_docs_table(),
        _format_status_badge(),
        gr.update(choices=["All Documents"] + doc_names, value="All Documents"),
        gr.update(choices=doc_names, value=doc_names[0] if doc_names else None),
    )


def handle_clear_kb():
    pipeline.clear_knowledge_base()
    return (
        "Cleared all indexed documents from the vector store.",
        _format_docs_table(),
        _format_status_badge(),
        gr.update(choices=["All Documents"], value="All Documents"),
        gr.update(choices=[], value=None),
        [],
        "_Citations will appear here after you ask a question._",
    )


def handle_set_gemini_key(api_key: str, model_name: str):
    """Session-only Gemini activation (does not write secrets to disk on public hosts)."""
    key = (api_key or "").strip()
    model = (model_name or "gemini-3.5-flash-lite").strip()
    if not key:
        return "", "Please paste your Gemini API key first.", _format_docs_table(), _format_status_badge()

    had_hash = not getattr(pipeline.embedder, "model_name", "").startswith("gemini:")
    pipeline.generator = GeminiGenerator(api_key=key, model=model)
    pipeline.embedder = GeminiEmbedder(
        api_key=key,
        model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        output_dim=768,
    )
    pipeline.retriever.embedder = pipeline.embedder

    if had_hash:
        # Avoid mixing hash vectors with neural Gemini vectors
        pipeline.clear_knowledge_base()
        pipeline.load_sample_documents()
        note = f"Gemini activated (`{model}` + `gemini-embedding-001`). Re-indexed sample docs with neural embeddings."
    else:
        note = f"Gemini activated for this session (model: `{model}`)."

    return "", note, _format_docs_table(), _format_status_badge()


def handle_ask(
    question: str,
    history: list[dict[str, str]] | None,
    top_k: int,
    min_similarity: float,
    source_filter: str,
    backend_choice: str,
):
    history = list(history or [])
    if not question or not question.strip():
        return "", history, "_Please enter a question to search the uploaded documents._", _format_status_badge()

    active_filter = None if (not source_filter or source_filter == "All Documents") else source_filter
    backend_override = None if backend_choice == "default" else backend_choice

    ans = pipeline.ask(
        query=question,
        top_k=int(top_k),
        min_similarity=float(min_similarity),
        source_filter=active_filter,
        backend_override=backend_override,
    )
    reply = ans.answer
    if not ans.abstained and ans.citations:
        src_list = ", ".join(f"[Source {c.source_id}: {c.source} p.{c.page}]" for c in ans.citations)
        reply = f"{reply}\n\n**Sources:** {src_list}"

    history.append({"role": "user", "content": question.strip()})
    history.append({"role": "assistant", "content": reply})
    return "", history, _format_citations_markdown(ans), _format_status_badge()


CUSTOM_CSS = """
.app-header {
    padding: 16px 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #f8fafc;
    margin-bottom: 12px;
}
.app-header h1 { margin: 0 0 6px 0; font-size: 1.65rem; color: #ffffff; }
.app-header p { margin: 0; opacity: 0.9; font-size: 0.95rem; }
.docs-table-box table { width: 100%; table-layout: auto; font-size: 0.85rem; }
.docs-table-box th, .docs-table-box td { white-space: nowrap; padding: 6px 8px; }
.docs-table-box td:first-child { white-space: normal; word-break: break-word; max-width: 170px; }
.docs-table-box { overflow-x: auto; }
"""


def build_ui() -> gr.Blocks:
    initial_docs = [d["source"] for d in pipeline.list_documents()]
    with gr.Blocks(title="Arrowstack RAG Knowledge Assistant") as demo:
        gr.HTML(
            """
            <div class="app-header">
                <h1>Arrowstack RAG Knowledge Assistant</h1>
                <p>Upload approved company PDF or TXT documents and ask grounded questions with verified source citations.</p>
            </div>
            """
        )
        status_md = gr.Markdown(_format_status_badge())

        with gr.Row():
            with gr.Column(scale=4):
                gr.Markdown("### 1. Document Knowledge Base")
                file_input = gr.File(
                    label="Upload PDF or TXT documents (auto-indexes on upload)",
                    file_types=[".pdf", ".txt"],
                    file_count="multiple",
                )
                with gr.Row():
                    upload_btn = gr.Button("Index Uploaded Files", variant="primary")
                    sample_btn = gr.Button("Load Sample Docs")
                upload_status = gr.Textbox(
                    label="Processing Status",
                    lines=4,
                    interactive=False,
                    placeholder="Upload documents or click 'Load Sample Docs' to begin...",
                )
                docs_table = gr.Markdown(_format_docs_table(), elem_classes=["docs-table-box"])

                with gr.Accordion("Gemini API Key (Optional Override)", open=False):
                    gemini_key_box = gr.Textbox(
                        label="Paste Gemini API Key (masked, session only)",
                        type="password",
                        placeholder="Or set GEMINI_API_KEY in Render Environment Variables",
                    )
                    gemini_model_dd = gr.Dropdown(
                        label="Gemini Model",
                        choices=["gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3.1-flash-lite"],
                        value=settings.gemini_model,
                        allow_custom_value=True,
                    )
                    save_key_btn = gr.Button("Activate Gemini", variant="secondary")
                    key_status_md = gr.Markdown(
                        "_Gemini env var detected and active._"
                        if settings.gemini_api_key
                        else "_Using local lightweight mode until a Gemini key is provided._"
                    )

                with gr.Accordion("Manage Indexed Documents", open=False):
                    delete_dropdown = gr.Dropdown(
                        label="Document to remove",
                        choices=initial_docs,
                        value=initial_docs[0] if initial_docs else None,
                    )
                    with gr.Row():
                        delete_btn = gr.Button("Delete Selected")
                        clear_btn = gr.Button("Clear All", variant="stop")

                with gr.Accordion("Retrieval & Chunking Settings", open=False):
                    chunk_size_slider = gr.Slider(200, 1500, value=settings.chunk_size, step=50, label="Chunk Size (chars)")
                    chunk_overlap_slider = gr.Slider(0, 300, value=settings.chunk_overlap, step=20, label="Chunk Overlap (chars)")
                    top_k_slider = gr.Slider(1, 10, value=settings.top_k, step=1, label="Top-K Chunks")
                    min_sim_slider = gr.Slider(0.0, 0.95, value=settings.min_similarity, step=0.05, label="Min Similarity Threshold")
                    source_filter_dd = gr.Dropdown(
                        label="Filter by Document",
                        choices=["All Documents"] + initial_docs,
                        value="All Documents",
                    )
                    backend_dd = gr.Dropdown(
                        label="Answer Generator Backend",
                        choices=["default", "extractive", "gemini", "groq"],
                        value="default",
                    )

            with gr.Column(scale=7):
                gr.Markdown("### 2. Ask Questions")
                chatbot = gr.Chatbot(
                    label="Knowledge Assistant Chat",
                    height=420,
                    buttons=["copy"],
                    placeholder="Ask anything about your uploaded Arrowstack documents...",
                )
                with gr.Row():
                    question_box = gr.Textbox(
                        label="Your Question",
                        placeholder="e.g., How many annual paid leave days do full-time employees get?",
                        scale=5,
                        show_label=False,
                    )
                    ask_btn = gr.Button("Ask", variant="primary", scale=1)

                gr.Examples(
                    examples=[
                        "Summarize this document",
                        "How many annual paid leave days do full-time employees receive?",
                        "What are the office days for the hybrid schedule?",
                        "What is the response SLA for a SEV-1 incident?",
                        "What is Arrowstack's international flight travel reimbursement rate?",
                    ],
                    inputs=question_box,
                )

                with gr.Accordion("Source Citations & Validation Details", open=True):
                    citations_md = gr.Markdown("_Citations will appear here after you ask a question._")

        save_key_btn.click(
            fn=handle_set_gemini_key,
            inputs=[gemini_key_box, gemini_model_dd],
            outputs=[gemini_key_box, key_status_md, docs_table, status_md],
        )
        file_input.upload(
            fn=handle_upload,
            inputs=[file_input, chunk_size_slider, chunk_overlap_slider],
            outputs=[upload_status, docs_table, status_md, source_filter_dd, delete_dropdown],
        )
        upload_btn.click(
            fn=handle_upload,
            inputs=[file_input, chunk_size_slider, chunk_overlap_slider],
            outputs=[upload_status, docs_table, status_md, source_filter_dd, delete_dropdown],
        )
        sample_btn.click(
            fn=handle_load_samples,
            inputs=[],
            outputs=[upload_status, docs_table, status_md, source_filter_dd, delete_dropdown],
        )
        delete_btn.click(
            fn=handle_delete_doc,
            inputs=[delete_dropdown],
            outputs=[upload_status, docs_table, status_md, source_filter_dd, delete_dropdown],
        )
        clear_btn.click(
            fn=handle_clear_kb,
            inputs=[],
            outputs=[upload_status, docs_table, status_md, source_filter_dd, delete_dropdown, chatbot, citations_md],
        )
        ask_inputs = [question_box, chatbot, top_k_slider, min_sim_slider, source_filter_dd, backend_dd]
        ask_outputs = [question_box, chatbot, citations_md, status_md]
        ask_btn.click(fn=handle_ask, inputs=ask_inputs, outputs=ask_outputs)
        question_box.submit(fn=handle_ask, inputs=ask_inputs, outputs=ask_outputs)

    return demo


def main() -> None:
    demo = build_ui()
    port = int(os.getenv("PORT", str(settings.gradio_server_port)))
    demo.launch(server_name="0.0.0.0", server_port=port, share=False, css=CUSTOM_CSS)


if __name__ == "__main__":
    main()
