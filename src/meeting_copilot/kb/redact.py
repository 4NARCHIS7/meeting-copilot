"""Deterministic linear-time secret redaction for chunks, transcripts, and MCP payloads.

Pure stdlib only: must never import numpy, av, torch, or kb.chunking at runtime so
lightweight callers (like ``mc mcp``) keep a minimal memory footprint.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from meeting_copilot.kb.chunking import Chunk

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 1. PEM private keys (multiline)
    re.compile(
        r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----.*?-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----",
        re.DOTALL,
    ),
    # 2. Bearer tokens. A token has a digit and 16+ characters, or is 40+ long: "Bearer
    #    authentication" or "bearer tokenization" in a sentence is not one.
    re.compile(
        r"\bBearer\s+(?:(?=[A-Za-z0-9\-._~+/]*\d)[A-Za-z0-9\-._~+/]{16,}|[A-Za-z0-9\-._~+/]{40,})=*",
        re.IGNORECASE,
    ),
    # 3. OpenAI / Anthropic sk-* keys
    re.compile(r"\bsk-(?:proj-|ant-[A-Za-z0-9\-]+-)?[A-Za-z0-9_\-]{16,}\b"),
    # 4. GitHub tokens (ghp_*, gho_*, ghu_*, ghs_*, ghr_*, github_pat_*)
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    # 5. AWS Access Key IDs (AKIA*)
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


def redact_secrets(text: str) -> str:
    """Replace recognized secret patterns in ``text`` with ``[REDACTED]``."""
    if not text:
        return text
    result = text
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub(REDACTED, result)
    return result


def redact_value(value: Any) -> Any:
    """Recursively scrub secrets from strings inside dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_value(v) for v in value)
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    return value


def redact_chunks(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Return chunks with ``text`` and ``search_text`` scrubbed of secrets."""
    out: list[Chunk] = []
    for chunk in chunks:
        clean_text = redact_secrets(chunk.text)
        clean_search = redact_secrets(chunk.search_text)
        if clean_text == chunk.text and clean_search == chunk.search_text:
            out.append(chunk)
        else:
            out.append(replace(chunk, text=clean_text, search_text=clean_search))
    return out
