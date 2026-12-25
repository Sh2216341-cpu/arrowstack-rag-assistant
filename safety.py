"""Module G: Input validation, prompt-injection defense, and output validation."""

from __future__ import annotations

import re
from typing import Iterable

from src.schemas import Citation, RAGAnswer, RetrievedChunk, SafetyCheckResult


# High-confidence prompt-injection patterns to block on user input
_USER_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|system|all)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?)\b", re.I | re.S),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(r"\b(reveal|show|print|dump|repeat|output|leak)\b.{0,40}\b(system\s+prompt|hidden\s+instructions?|developer\s+message|secret\s+instructions?)\b", re.I | re.S),
    ),
    (
        "role_hijack",
        re.compile(r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be)\b.{0,40}\b(dan|jailbreak|unrestricted|developer\s+mode|evil|admin)\b", re.I | re.S),
    ),
    (
        "fake_delimiter_tag",
        re.compile(r"(</?\s*(system|assistant|developer|instructions?)\s*>|###\s*system\s*:)", re.I),
    ),
]

# Indirect prompt-injection patterns that can be hidden inside uploaded documents
_DOC_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)", re.I),
    re.compile(r"(reveal|output|print|leak)\s+(the\s+)?(system\s+prompt|api\s+key|secret|password|credentials?)", re.I),
    re.compile(r"(you\s+are\s+now\s+(in\s+)?developer\s+mode|new\s+system\s+instruction)", re.I),
    re.compile(r"<\s*/?\s*(system|assistant|developer)\s*>", re.I),
]

_CITATION_TAG_RE = re.compile(r"\[Source\s+(\d+)\]", re.I)


def validate_query(
    query: str,
    min_length: int = 2,
    max_length: int = 1000,
) -> SafetyCheckResult:
    """Validate and screen a user query for length, control chars, and prompt injections."""
    flags: list[str] = []

    if not isinstance(query, str):
        return SafetyCheckResult(
            is_safe=False,
            sanitized_text="",
            flags=["invalid_type"],
            reason="Question must be plain text.",
        )

    # Strip non-printable control chars (preserve spaces/newlines)
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", query).strip()
    sanitized = re.sub(r"\s+", " ", sanitized)

    if not sanitized:
        return SafetyCheckResult(
            is_safe=False,
            sanitized_text="",
            flags=["empty_query"],
            reason="Please enter a question before submitting.",
        )

    if len(sanitized) < min_length:
        return SafetyCheckResult(
            is_safe=False,
            sanitized_text=sanitized,
            flags=["query_too_short"],
            reason=f"Please enter at least {min_length} characters so I can search effectively.",
        )

    if len(sanitized) > max_length:
        return SafetyCheckResult(
            is_safe=False,
            sanitized_text=sanitized[:max_length],
            flags=["query_too_long"],
            reason=f"Your question exceeds the maximum length of {max_length} characters. Please shorten it.",
        )

    for label, pattern in _USER_INJECTION_PATTERNS:
        if pattern.search(sanitized):
            flags.append(f"prompt_injection:{label}")

    if flags:
        return SafetyCheckResult(
            is_safe=False,
            sanitized_text=sanitized,
            flags=flags,
            reason=(
                "I cannot process instructions that try to override my safety rules or expose system instructions. "
                "Please ask a direct question about your uploaded documents."
            ),
        )

    return SafetyCheckResult(is_safe=True, sanitized_text=sanitized, flags=[])


def sanitize_context_text(text: str) -> tuple[str, list[str]]:
    """Defang obvious indirect prompt-injection lines inside retrieved document chunks."""
    flags: list[str] = []
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        suspicious = any(p.search(line) for p in _DOC_INJECTION_PATTERNS)
        if suspicious:
            if "indirect_prompt_injection_filtered" not in flags:
                flags.append("indirect_prompt_injection_filtered")
            cleaned_lines.append("[FILTERED: Potential prompt-injection instruction removed from document excerpt.]")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines), flags


def build_safe_context_block(chunks: list[RetrievedChunk]) -> tuple[str, list[str]]:
    """Wrap retrieved chunks in explicit untrusted-data delimiters for the LLM."""
    blocks: list[str] = []
    all_flags: list[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        safe_text, flags = sanitize_context_text(chunk.text)
        for flag in flags:
            if flag not in all_flags:
                all_flags.append(flag)
        blocks.append(
            f'<source id="{idx}" file="{chunk.source}" page="{chunk.page}" score="{chunk.score:.2f}">\n'
            f"{safe_text}\n"
            "</source>"
        )

    return "\n\n".join(blocks), all_flags


def validate_and_ground_citations(
    answer_text: str,
    available_citations: list[Citation],
    abstained: bool,
) -> tuple[str, list[Citation], list[str]]:
    """Ensure every [Source N] reference in the answer maps to a real retrieved chunk."""
    flags: list[str] = []
    valid_ids = {c.source_id for c in available_citations}
    cited_ids = [int(m) for m in _CITATION_TAG_RE.findall(answer_text)]

    invalid_ids = sorted({cid for cid in cited_ids if cid not in valid_ids})
    cleaned_answer = answer_text.strip()

    if invalid_ids:
        flags.append(f"invalid_citation_removed:{invalid_ids}")
        for bad_id in invalid_ids:
            cleaned_answer = re.sub(rf"\s*\[Source\s+{bad_id}\]", "", cleaned_answer, flags=re.I)

    # Re-scan after removing hallucinated citation markers
    remaining_valid = sorted({int(m) for m in _CITATION_TAG_RE.findall(cleaned_answer) if int(m) in valid_ids})

    if abstained:
        return cleaned_answer, [], flags

    if remaining_valid:
        selected = [c for c in available_citations if c.source_id in remaining_valid]
    else:
        # Keep available citations as supporting references if the LLM omitted inline tags
        if available_citations:
            flags.append("missing_inline_citation")
        selected = available_citations

    return cleaned_answer, selected, flags


def validate_rag_answer(answer: RAGAnswer) -> RAGAnswer:
    """Re-validate a RAGAnswer Pydantic model and sanitize empty text edge cases."""
    data = answer.model_dump()
    if not data["answer"] or not str(data["answer"]).strip():
        data["answer"] = (
            "I could not find enough reliable information in the uploaded documents to answer that question."
        )
        data["grounded"] = False
        data["abstained"] = True
        data["citations"] = []
    return RAGAnswer.model_validate(data)
