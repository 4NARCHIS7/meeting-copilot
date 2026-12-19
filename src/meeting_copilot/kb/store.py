"""Knowledge-base writes: documents in, meetings re-indexed, vectors kept consistent.

Every write follows the same shape:
1. compute chunks and embeddings outside any transaction (slow, read-only);
2. in one short transaction, delete the owner's old chunks and insert the new ones.
Triggers remove the old full-text rows, ON DELETE CASCADE removes the old vectors, and the
UNIQUE (owner, ordinal) index makes a duplicate chunk impossible rather than unlikely.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from meeting_copilot.audio import Channel
from meeting_copilot.constants import MAX_TITLE_CHARS, MIB
from meeting_copilot.db import inserted_id, read_snapshot
from meeting_copilot.extract import (
    MAX_DOCUMENT_CHARS,
    SUFFIX_KINDS,
    ExtractError,
    decode_text,
)
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.chunking import (
    Chunk,
    chunk_markdown,
    chunk_meeting,
    chunk_pages,
    chunk_plain_text,
)
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.redact import redact_chunks as redact_chunks
from meeting_copilot.kb.redact import redact_secrets as redact_secrets
from meeting_copilot.kb.text import fts_document
from meeting_copilot.transcripts import StoredSegment
from meeting_copilot.workspace import SHARED, Scope

if TYPE_CHECKING:
    from meeting_copilot.extract.worker import Extractor
    from meeting_copilot.kb.reader import OcrCache

# What the web upload takes (and the demo): parsed in this process, as before ADR 0007.
SUPPORTED_SUFFIXES = {".md": "md", ".markdown": "md", ".txt": "txt", ".pdf": "pdf"}
# With an ``extract.worker.Extractor`` (local mode, CLI, connected folders) also Word,
# PowerPoint, Excel and pictures, parsed in the isolated worker, scans recognised.
EXTENDED_SUFFIXES = frozenset(SUFFIX_KINDS)
MAX_PDF_PAGES = 300


class KnowledgeBaseError(RuntimeError):
    pass


class NotFoundError(KnowledgeBaseError):
    """The meeting or document does not exist (or is not in the caller's workspace)."""


class EmbeddingMismatchError(KnowledgeBaseError):
    pass


class DocumentError(KnowledgeBaseError):
    """A file that cannot be added; the message reads "<name>: <why>".

    ``code`` says why, so the web UI can word it (``ui_text``): an ``ExtractError`` code
    (unsupported, too_large, encrypted, damaged, timeout, crashed, no_ocr) or one of
    no_text, no_timestamps, not_a_file, quota.
    """

    def __init__(self, name: str, why: str, *, code: str) -> None:
        super().__init__(f"{name}: {why}")
        self.name, self.code = name, code


class QuotaError(DocumentError):
    """The document would exceed the workspace's limit (demo sandboxes)."""

    def __init__(self, name: str, why: str) -> None:
        super().__init__(name, why, code="quota")


# ------------------------------------------------------------------------ model guard


def _meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM kb_meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def stored_embedding_model(conn: sqlite3.Connection) -> tuple[str, int] | None:
    name, dim = _meta(conn, "embedding_model"), _meta(conn, "embedding_dim")
    return (name, int(dim)) if name and dim else None


def documents_for(conn: sqlite3.Connection, scope: Scope) -> list[sqlite3.Row]:
    """The documents ``scope`` sees, newest first, with their number of search chunks and
    whether a connected folder holds them (``chunks``, ``in_folder``)."""
    where, params = scope.where("d.workspace")
    return conn.execute(
        "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id)"  # noqa: S608
        " AS chunks, EXISTS(SELECT 1 FROM folder_files ff WHERE ff.document_id = d.id)"
        f" AS in_folder FROM documents d WHERE {where} ORDER BY d.id DESC",
        params,
    ).fetchall()


def index_totals(conn: sqlite3.Connection, scope: Scope) -> tuple[int, int]:
    """(search chunks, meetings with chunks) that ``scope`` sees."""
    where, params = scope.where("workspace")
    row = conn.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT meeting_id) FROM chunks WHERE {where}",  # noqa: S608
        params,
    ).fetchone()
    return row[0], row[1]


def document_chunks(conn: sqlite3.Connection, document_id: int, workspace: str) -> list[dict]:
    """A document's chunks in order, as the document page shows them."""
    rows = conn.execute(
        "SELECT ordinal, page, section, text FROM chunks"
        " WHERE document_id = ? AND workspace = ? ORDER BY ordinal",
        (document_id, workspace),
    ).fetchall()
    return [dict(r) for r in rows]


def check_embedding_model(conn: sqlite3.Connection, embedder: Embedder) -> None:
    """Refuse to mix vectors of different models: their similarities mean nothing together."""
    embedder.load()
    stored = stored_embedding_model(conn)
    if stored and stored != (embedder.name, embedder.dim):
        raise EmbeddingMismatchError(
            f"The knowledge base was indexed with {stored[0]} ({stored[1]}-d), "
            f"but the current model is {embedder.name} ({embedder.dim}-d). "
            "Run `mc reindex --all` to re-embed everything with the current model."
        )


def _record_model(conn: sqlite3.Connection, embedder: Embedder) -> None:
    conn.executemany(
        "INSERT INTO kb_meta (key, value) VALUES (?, ?)"
        " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        [("embedding_model", embedder.name), ("embedding_dim", str(embedder.dim))],
    )


# ---------------------------------------------------------------------- chunk writing

_OWNER_TABLES = {"meeting_id": "meetings", "document_id": "documents"}


def _vector_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def _replace_chunks(
    conn: sqlite3.Connection,
    owner_column: str,
    owner_id: int,
    chunks: list[Chunk],
    vectors: np.ndarray,
    *,
    expected_workspace: str | None = None,
) -> None:
    """Swap the owner's chunks for new ones. The caller holds the transaction.
    ``expected_workspace``: the owner must (still) be in it, else KnowledgeBaseError."""
    table = _OWNER_TABLES.get(owner_column)  # never interpolate anything else into SQL
    if table is None:
        raise ValueError(owner_column)
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    owner_sql = f"SELECT workspace FROM {table} WHERE id = ?"  # noqa: S608
    row = conn.execute(owner_sql, (owner_id,)).fetchone()
    if row is None or (expected_workspace is not None and row[0] != expected_workspace):
        raise NotFoundError(f"{table[:-1].capitalize()} #{owner_id} does not exist")
    workspace = row[0]
    chunks = redact_chunks(chunks)
    conn.execute(f"DELETE FROM chunks WHERE {owner_column} = ?", (owner_id,))  # noqa: S608
    for chunk, vector in zip(chunks, vectors, strict=True):
        clean_text = redact_secrets(chunk.text)
        clean_search = redact_secrets(chunk.search_text)
        cur = conn.execute(
            f"INSERT INTO chunks ({owner_column}, workspace, ordinal, text,"  # noqa: S608
            " search_text, t_start, t_end, page, section) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                owner_id,
                workspace,
                chunk.ordinal,
                clean_text,
                clean_search,
                chunk.t_start,
                chunk.t_end,
                chunk.page,
                chunk.section,
            ),
        )
        chunk_id = cur.lastrowid
        conn.execute(
            "INSERT INTO chunks_fts (rowid, stems) VALUES (?, ?)",
            (chunk_id, fts_document(clean_search)),
        )
        conn.execute(
            "INSERT INTO chunk_vectors (chunk_id, vector) VALUES (?, ?)",
            (chunk_id, _vector_blob(vector)),
        )


# --------------------------------------------------------------------------- meetings


def meeting_context(title: str, started_at: str | None) -> str:
    return f"{title} ({started_at[:10]})" if started_at else title


@dataclass(frozen=True)
class _MeetingPlan:
    meeting_id: int
    workspace: str  # where the meeting was when its segments were read
    text_updates: list[tuple[str, int]]  # (new segment text, segment id)
    chunks: list[Chunk]
    vectors: np.ndarray


def _plan_meeting(
    conn: sqlite3.Connection,
    embedder: Embedder,
    meeting_id: int,
    glossary: Glossary | None,
    workspace: str | None = None,
) -> _MeetingPlan:
    with read_snapshot(conn):  # the meeting and its segments as one consistent state
        meeting = conn.execute(
            "SELECT title, started_at, workspace FROM meetings WHERE id = ?", (meeting_id,)
        ).fetchone()
        if meeting is None or (workspace is not None and meeting["workspace"] != workspace):
            raise NotFoundError(f"Meeting #{meeting_id} does not exist")
        rows = conn.execute(
            "SELECT id, channel, speaker, t_start, t_end, text, text_raw FROM segments"
            " WHERE meeting_id = ? ORDER BY t_start, channel, id",
            (meeting_id,),
        ).fetchall()
    updates: list[tuple[str, int]] = []
    segments: list[StoredSegment] = []
    for r in rows:
        raw_text = redact_secrets(r["text_raw"])
        text = (
            redact_secrets(glossary.apply(raw_text))
            if glossary is not None
            else redact_secrets(r["text"])
        )
        if text != r["text"]:
            updates.append((text, r["id"]))
        segments.append(
            StoredSegment(
                Channel(r["channel"]), r["t_start"], r["t_end"], text, r["text_raw"], r["speaker"]
            )
        )
    chunks = chunk_meeting(
        segments, context=meeting_context(meeting["title"], meeting["started_at"])
    )
    vectors = embedder.embed_passages([c.search_text for c in chunks])
    return _MeetingPlan(meeting_id, meeting["workspace"], updates, chunks, vectors)


def _apply_meeting_plan(conn: sqlite3.Connection, plan: _MeetingPlan) -> None:
    conn.executemany("UPDATE segments SET text = ? WHERE id = ?", plan.text_updates)
    # The meeting may have been deleted while its chunks were embedded.
    _replace_chunks(
        conn,
        "meeting_id",
        plan.meeting_id,
        plan.chunks,
        plan.vectors,
        expected_workspace=plan.workspace,
    )


def reindex_meeting(
    conn: sqlite3.Connection,
    embedder: Embedder,
    meeting_id: int,
    *,
    glossary: Glossary | None = None,
    workspace: str | None = None,
) -> int:
    """Rebuild one meeting's chunks, full-text rows and vectors from its segments.

    Idempotent: running it twice gives the same chunks, never duplicates. Use it after
    * re-transcription: replace the meeting's segments, then call this;
    * a glossary update: pass ``glossary`` and every segment's ``text`` is recomputed from
      the untouched ``text_raw`` first, so new term fixes apply to old meetings too.
    Returns the number of chunks. Segments and chunks change in one transaction.
    ``workspace``: the meeting must be in it (NotFoundError otherwise).
    """
    check_embedding_model(conn, embedder)
    plan = _plan_meeting(conn, embedder, meeting_id, glossary, workspace)
    with conn:
        _apply_meeting_plan(conn, plan)
        _record_model(conn, embedder)
    return len(plan.chunks)


def import_transcript(
    conn: sqlite3.Connection,
    embedder: Embedder,
    path: Path,
    *,
    glossary: Glossary | None = None,
    max_bytes: int,
    workspace: str = SHARED,
) -> tuple[int, int]:
    """Store a plain-text transcript (format: ``transcripts.parse_transcript``) as a meeting
    and index it. Returns (meeting id, number of chunks)."""
    from meeting_copilot.transcripts import parse_transcript, save_meeting

    if path.stat().st_size > max_bytes:
        raise DocumentError(
            _safe_name(path), f"larger than {max_bytes / MIB:.0f} MB", code="too_large"
        )
    parsed = parse_transcript(
        _decode_text(path.read_bytes(), _safe_name(path)), default_title=path.stem
    )
    if not parsed.segments:
        raise DocumentError(_safe_name(path), "no timestamped lines found", code="no_timestamps")
    segments = [
        StoredSegment(
            s.channel,
            s.t_start,
            s.t_end,
            redact_secrets(
                glossary.apply(redact_secrets(s.text_raw)) if glossary is not None else s.text
            ),
            redact_secrets(s.text_raw),
            s.speaker,
        )
        for s in parsed.segments
    ]
    meeting_id = save_meeting(
        conn,
        title=parsed.title,
        source_name=_safe_name(path),
        duration_s=max(s.t_end for s in segments),
        stt_engine="import",
        language="ru",
        segments=segments,
        started_at=parsed.date,
        workspace=workspace,
    )
    return meeting_id, reindex_meeting(conn, embedder, meeting_id)


# -------------------------------------------------------------------------- documents


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    name: str
    chunks: int
    created: bool  # False: the same file (by SHA-256) was already in the knowledge base


def _safe_name(path: Path) -> str:
    """File name only (no directories, even Windows-style), no control characters."""
    raw = path.name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", raw).strip() or "document"
    return name[:MAX_TITLE_CHARS]


def _decode_text(data: bytes, name: str) -> str:
    try:
        return decode_text(data, MAX_DOCUMENT_CHARS)
    except ExtractError as exc:
        raise DocumentError(name, str(exc), code=exc.code) from None


def _pdf_pages(data: bytes, name: str) -> list[str]:
    from meeting_copilot.extract import Limits
    from meeting_copilot.extract.pdf import pdf_pages

    limits = Limits(max_pdf_pages=MAX_PDF_PAGES, max_chars=MAX_DOCUMENT_CHARS)
    try:
        pages, _scanned = pdf_pages(data, limits)
    except ExtractError as exc:
        if exc.code == "encrypted":
            message = "encrypted PDFs are not supported"
        elif exc.code == "too_large" and "pages" in str(exc):
            message = f"more than {MAX_PDF_PAGES} pages"
        elif exc.code == "too_large":
            message = f"more than {MAX_DOCUMENT_CHARS:,} characters"
        else:
            cause = exc.__cause__.__class__.__name__ if exc.__cause__ else "error"
            message = f"cannot read PDF ({cause})"
        raise DocumentError(name, message, code=exc.code) from exc
    return pages


def chunk_document(data: bytes, name: str, kind: str) -> tuple[list[Chunk], int | None]:
    """Parse a document's bytes into chunks; returns (chunks, page count for PDFs)."""
    if kind == "pdf":
        pages = [redact_secrets(page) for page in _pdf_pages(data, name)]
        return chunk_pages(pages, context=name), len(pages)
    text = redact_secrets(_decode_text(data, name))
    if kind == "md":
        return chunk_markdown(text, context=name), None
    return chunk_plain_text(text, context=name), None


@dataclass(frozen=True)
class PreparedDocument:
    """A parsed document, not stored yet: the CPU-bound half of ``ingest_document``."""

    name: str
    kind: str
    sha256: str
    size: int
    pages: int | None
    chunks: list[Chunk]


def prepare_document(
    path: Path,
    *,
    max_bytes: int,
    name: str | None = None,
    extractor: Extractor | None = None,
    ocr_cache: OcrCache | None = None,
) -> PreparedDocument:
    """Read, hash, parse and chunk a document. Touches no database (except ``ocr_cache``),
    so the server can do it outside its indexing lock.

    ``name``: what to show and cite (an upload's original file name); default: path's name.
    The file type is decided by that name's extension and checked against the content.
    Without ``extractor``: .md / .txt / .pdf, parsed in this process (the demo's uploads).
    With it: every kind of ``EXTENDED_SUFFIXES``, parsed in the isolated worker, scanned
    pages recognised when a recogniser is available.
    """
    name = _safe_name(Path(name) if name else path)
    if extractor is not None:
        return _prepare_extended(path, name, max_bytes, extractor, ocr_cache)
    kind = SUPPORTED_SUFFIXES.get(Path(name).suffix.lower())
    if kind is None:
        raise DocumentError(
            name,
            f"unsupported type; use {', '.join(sorted(SUPPORTED_SUFFIXES))}",
            code="unsupported",
        )
    size = path.stat().st_size
    if size > max_bytes:  # checked before reading anything into memory
        raise DocumentError(
            name,
            f"{size / MIB:.1f} MB, the limit is {max_bytes / MIB:.0f} MB",
            code="too_large",
        )
    data = path.read_bytes()
    chunks, pages = chunk_document(data, name, kind)
    if not chunks:
        raise DocumentError(
            name, "no text found (a scanned PDF needs OCR, not supported)", code="no_text"
        )
    return PreparedDocument(name, kind, hashlib.sha256(data).hexdigest(), size, pages, chunks)


def _prepare_extended(
    path: Path, name: str, max_bytes: int, extractor: Extractor, ocr_cache: OcrCache | None
) -> PreparedDocument:
    from meeting_copilot.extract import kind_of
    from meeting_copilot.kb.reader import hash_fd, read_file

    kind = kind_of(name)
    if kind is None:
        raise DocumentError(
            name,
            f"unsupported type; use {', '.join(sorted(EXTENDED_SUFFIXES))}",
            code="unsupported",
        )
    size = path.stat().st_size
    if size > max_bytes:
        raise DocumentError(
            name,
            f"{size / MIB:.1f} MB, the limit is {max_bytes / MIB:.0f} MB",
            code="too_large",
        )
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise DocumentError(name, "not a regular file", code="not_a_file")
        sha256, size = hash_fd(fd, max_bytes)
        recognize = extractor.ocr_available()
        result = read_file(
            fd, kind, name, sha256, extractor=extractor, recognize=recognize, cache=ocr_cache
        )
    except ExtractError as exc:
        raise DocumentError(name, str(exc), code=exc.code) from exc
    finally:
        os.close(fd)
    if not result.chunks:
        if result.ocr_pending:
            why = "no text found (scanned pages need text recognition: macOS with the ocr extra)"
            raise DocumentError(name, why, code="no_ocr")
        raise DocumentError(name, "no text found", code="no_text")
    return PreparedDocument(name, kind, sha256, size, result.pages, result.chunks)


def store_document(
    conn: sqlite3.Connection,
    embedder: Embedder,
    doc: PreparedDocument,
    *,
    workspace: str = SHARED,
    max_chunks: int | None = None,
) -> IngestResult:
    """Embed and store a prepared document. The same content twice in one workspace is
    stored once. ``max_chunks``: refuse a document that would add more search chunks than
    this (checked before any embedding is computed)."""
    existing = conn.execute(
        "SELECT d.id, d.name, COUNT(c.id) FROM documents d LEFT JOIN chunks c"
        " ON c.document_id = d.id WHERE d.workspace = ? AND d.sha256 = ? GROUP BY d.id",
        (workspace, doc.sha256),
    ).fetchone()
    if existing:
        # The same content may be there because a connected folder holds it: from now on a
        # person has added it too, so it stays when the folder lets it go.
        with conn:
            conn.execute("UPDATE documents SET uploaded = 1 WHERE id = ?", (existing[0],))
        return IngestResult(existing[0], existing[1], existing[2], created=False)
    clean_chunks = redact_chunks(doc.chunks)
    if max_chunks is not None and len(clean_chunks) > max_chunks:
        raise QuotaError(
            doc.name,
            f"{len(clean_chunks)} search fragments, only {max(0, max_chunks)} more allowed",
        )
    check_embedding_model(conn, embedder)
    vectors = embedder.embed_passages([c.search_text for c in clean_chunks])
    with conn:
        # The same content may have arrived while this one was embedded (a connected folder
        # syncing it, another upload): then it is that document, now uploaded as well.
        cur = conn.execute(
            "INSERT INTO documents (workspace, name, kind, sha256, size_bytes, pages)"
            " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (workspace, sha256) DO NOTHING",
            (workspace, doc.name, doc.kind, doc.sha256, doc.size, doc.pages),
        )
        if cur.rowcount == 1:
            document_id = inserted_id(cur)
            _replace_chunks(conn, "document_id", document_id, clean_chunks, vectors)
            _record_model(conn, embedder)
            return IngestResult(document_id, doc.name, len(clean_chunks), created=True)
        conn.execute(
            "UPDATE documents SET uploaded = 1 WHERE workspace = ? AND sha256 = ?",
            (workspace, doc.sha256),
        )
        won = conn.execute(
            "SELECT d.id, d.name, COUNT(c.id) FROM documents d LEFT JOIN chunks c"
            " ON c.document_id = d.id WHERE d.workspace = ? AND d.sha256 = ? GROUP BY d.id",
            (workspace, doc.sha256),
        ).fetchone()
    return IngestResult(won[0], won[1], won[2], created=False)


def ingest_document(
    conn: sqlite3.Connection,
    embedder: Embedder,
    path: Path,
    *,
    max_bytes: int,
    name: str | None = None,
    workspace: str = SHARED,
    max_chunks: int | None = None,
    extractor: Extractor | None = None,
) -> IngestResult:
    """Add a document: ``prepare_document`` then ``store_document``. With ``extractor``
    every kind of ``EXTENDED_SUFFIXES``, else .md / .txt / .pdf."""
    cache = None
    if extractor is not None:
        from meeting_copilot.extract import ocr
        from meeting_copilot.kb.reader import OcrCache

        cache = OcrCache(conn, ocr.engine_id(extractor.ocr_languages))
    doc = prepare_document(
        path, max_bytes=max_bytes, name=name, extractor=extractor, ocr_cache=cache
    )
    return store_document(conn, embedder, doc, workspace=workspace, max_chunks=max_chunks)


def save_folder_document(
    conn: sqlite3.Connection,
    embedder: Embedder,
    *,
    name: str,
    kind: str,
    sha256: str,
    size: int,
    pages: int | None,
    chunks: list[Chunk],
    document_id: int | None = None,
    link: Callable[[sqlite3.Connection, int], None] | None = None,
) -> int:
    """Store (or, with ``document_id``, re-chunk) a document that connected folders hold,
    in the shared workspace. Embeds first, then one short transaction, in which ``link``
    points the file at the document (``folder_files.document_id``): a crash can never leave
    a document no file holds. The trigger of migration 0007 removes it when the last link
    goes.

    Embedding takes seconds, and the same content may be stored meanwhile (an upload, a
    second process syncing the same folder): then the file is linked to that document,
    whose chunks stay as they are."""
    clean_chunks = redact_chunks(chunks)
    check_embedding_model(conn, embedder)
    vectors = embedder.embed_passages([c.search_text for c in clean_chunks])
    with conn:
        fresh = True
        if document_id is None:
            cur = conn.execute(
                "INSERT INTO documents (workspace, name, kind, sha256, size_bytes, pages,"
                " uploaded) VALUES (?, ?, ?, ?, ?, ?, 0)"
                " ON CONFLICT (workspace, sha256) DO NOTHING",
                (SHARED, name[:MAX_TITLE_CHARS], kind, sha256, size, pages),
            )
            if cur.rowcount == 1:
                document_id = inserted_id(cur)
            else:
                fresh = False
                document_id = conn.execute(
                    "SELECT id FROM documents WHERE workspace = ? AND sha256 = ?",
                    (SHARED, sha256),
                ).fetchone()[0]
        else:
            conn.execute("UPDATE documents SET pages = ? WHERE id = ?", (pages, document_id))
        if fresh:
            _replace_chunks(conn, "document_id", document_id, clean_chunks, vectors)
            _record_model(conn, embedder)
        if link is not None:
            link(conn, document_id)
    return document_id


# ---------------------------------------------------------------------------- reindex


def reindex_all(
    conn: sqlite3.Connection, embedder: Embedder, *, glossary: Glossary | None = None
) -> tuple[int, int]:
    """Re-embed the whole knowledge base with the current model (after switching models).

    Meetings are re-chunked from their segments (with ``glossary`` re-applied if given);
    document chunks keep their text and only get new vectors. Everything is computed
    first and written in one transaction, so a failure leaves the old index intact.
    Returns (meetings, documents) processed.
    """
    embedder.load()
    meeting_ids = [r[0] for r in conn.execute("SELECT id FROM meetings ORDER BY id")]
    plans = [_plan_meeting(conn, embedder, mid, glossary) for mid in meeting_ids]
    doc_rows = conn.execute(
        "SELECT id, text, search_text FROM chunks WHERE document_id IS NOT NULL ORDER BY id"
    ).fetchall()
    clean_doc_rows: list[tuple[int, str, str, bool]] = []
    for r in doc_rows:
        clean_text = redact_secrets(r["text"])
        clean_search = redact_secrets(r["search_text"])
        changed = clean_text != r["text"] or clean_search != r["search_text"]
        clean_doc_rows.append((r["id"], clean_text, clean_search, changed))
    doc_vectors = embedder.embed_passages([item[2] for item in clean_doc_rows])
    documents = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    with conn:
        for plan in plans:
            _apply_meeting_plan(conn, plan)
        changed_docs = [item for item in clean_doc_rows if item[3]]
        if changed_docs:
            conn.executemany(
                "UPDATE chunks SET text = ?, search_text = ? WHERE id = ?",
                [
                    (clean_text, clean_search, cid)
                    for cid, clean_text, clean_search, _ in changed_docs
                ],
            )
            conn.executemany(
                "DELETE FROM chunks_fts WHERE rowid = ?",
                [(cid,) for cid, _, _, _ in changed_docs],
            )
            conn.executemany(
                "INSERT INTO chunks_fts (rowid, stems) VALUES (?, ?)",
                [(cid, fts_document(clean_search)) for cid, _, clean_search, _ in changed_docs],
            )
        conn.executemany(
            "UPDATE chunk_vectors SET vector = ? WHERE chunk_id = ?",
            [
                (_vector_blob(v), item[0])
                for item, v in zip(clean_doc_rows, doc_vectors, strict=True)
            ],
        )
        _record_model(conn, embedder)
    return len(plans), documents
