"""From an opened file to search chunks: parse (in the worker), recognise scanned pages
(through the OCR cache), cut into citable chunks.

Used by connected folders, by `mc ingest` and by the evaluation corpus, so a document
reads the same however it arrives.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from dataclasses import dataclass, field, replace

from meeting_copilot.constants import MIB
from meeting_copilot.extract import (
    TEXT_KINDS,
    Extracted,
    ExtractError,
    Part,
    decode_text,
    sniff,
)
from meeting_copilot.extract.worker import Extractor
from meeting_copilot.kb.chunking import Chunk, chunk_markdown, chunk_parts, chunk_plain_text
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.notes import Note

UNITS = {"pptx": "слайд"}  # what Part.page counts; PDF pages otherwise ("стр.")


def hash_fd(fd: int, max_bytes: int) -> tuple[str, int]:
    """SHA-256 and size of an opened file, read from its start (pread: the offset is
    shared with the worker, so it is never moved)."""
    digest, offset = hashlib.sha256(), 0
    while chunk := os.pread(fd, MIB, offset):
        offset += len(chunk)
        if offset > max_bytes:
            raise ExtractError("too_large", f"larger than {max_bytes // MIB} MB")
        digest.update(chunk)
    return digest.hexdigest(), offset


class OcrCache:
    """Recognised pages by (content SHA-256, page, recogniser): a moved or renamed scan,
    or one whose reading was interrupted, is not recognised again."""

    def __init__(self, conn: sqlite3.Connection, engine: str) -> None:
        self.conn, self.engine = conn, engine

    def get(self, sha256: str, page: int) -> str | None:
        row = self.conn.execute(
            "SELECT text FROM ocr_cache WHERE sha256 = ? AND page = ? AND engine = ?",
            (sha256, page, self.engine),
        ).fetchone()
        return row[0] if row else None

    def put(self, sha256: str, page: int, text: str) -> None:
        clean_text = redact_secrets(text)
        with self.conn:  # at once: an interruption keeps every page already read
            self.conn.execute(
                "INSERT OR REPLACE INTO ocr_cache (sha256, page, engine, text) VALUES (?, ?, ?, ?)",
                (sha256, page, self.engine, clean_text),
            )


@dataclass
class ReadResult:
    kind: str
    chunks: list[Chunk]
    pages: int | None
    ocr_total: int = 0  # pages that are pictures of text (to be read, up to the limit)
    ocr_done: int = 0  # of those, how many have their text (recognised now or cached)
    ocr_read_now: int = 0  # recognised during this call (the slow part)
    notes: list[Note] = field(default_factory=list)

    @property
    def ocr_pending(self) -> int:
        return self.ocr_total - self.ocr_done


def _text_file(fd: int, kind: str, name: str, max_bytes: int) -> list[Chunk]:
    data = bytearray()
    while chunk := os.pread(fd, MIB, len(data)):
        data += chunk
        if len(data) > max_bytes:
            raise ExtractError("too_large", f"larger than {max_bytes // MIB} MB")
    sniff(bytes(data[:1024]), kind)
    text = redact_secrets(decode_text(bytes(data)))
    if kind == "md":
        return chunk_markdown(text, context=name)
    return chunk_plain_text(text, context=name)


def read_file(
    fd: int,
    kind: str,
    name: str,
    sha256: str,
    *,
    extractor: Extractor,
    recognize: bool,
    cache: OcrCache | None = None,
    ocr_max_pages: int = 30,
) -> ReadResult:
    """Chunks of an opened file. ``name``: what the chunks cite. ``recognize``: run the
    recogniser on scanned pages now (slow); otherwise only cached pages are used and the
    rest is counted in ``ocr_pending``. ExtractError when the file cannot be read."""
    if kind in TEXT_KINDS:
        chunks = _text_file(fd, kind, name, extractor.limits.max_bytes)
        return ReadResult(kind, chunks, None)
    extracted: Extracted = extractor.extract(fd, kind)
    wanted = extracted.ocr_pages[:ocr_max_pages]
    notes = list(extracted.notes)
    if len(extracted.ocr_pages) > len(wanted):
        notes.append(Note("ocr_first_pages", len(wanted), len(extracted.ocr_pages)))
    parts = [replace(p, text=redact_secrets(p.text)) for p in extracted.parts]
    done = read_now = 0
    for page in wanted:
        text = cache.get(sha256, page) if cache is not None else None
        if text is None and recognize:
            text = redact_secrets(extractor.recognize(fd, kind, page))
            read_now += 1
            if cache is not None:
                cache.put(sha256, page, text)
        if text is not None:
            text = redact_secrets(text)
            done += 1
            if text.strip():
                parts.append(Part(text=text, page=page if kind == "pdf" else None))
    parts.sort(key=lambda p: p.page or 0)  # stable: OCR pages fall into place by number
    chunks = chunk_parts(parts, context=name, unit=UNITS.get(kind, "стр."))
    return ReadResult(kind, chunks, extracted.pages, len(wanted), done, read_now, notes)
