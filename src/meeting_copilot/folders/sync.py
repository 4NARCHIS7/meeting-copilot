"""Bringing the index of a connected folder up to date.

One pass: walk the folder (``scan``), then for every supported file

1. size and modification time as recorded  -> unchanged, nothing read;
2. otherwise hash the content (SHA-256)     -> same hash: only the time is recorded;
3. a document with this hash already exists -> renamed, copied or restored: the path is
   linked to it, nothing parsed or embedded;
4. new content                              -> parsed (worker), chunked, embedded, stored.

Then paths the walk no longer finds are removed (their documents go with the last path),
unless the walk was incomplete or could not enter the directory they are in: a folder on
an unplugged disk, a directory without permission or a file limit must never look like
"everything was deleted". Scanned pages and pictures are recognised last (slow), newest
first, every page saved as soon as it is read, so an interrupted pass resumes there.

A file modified less than ``settle_s`` ago is left for the next pass: it may still be
being written (a large copy, an editor's save in several steps).
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from meeting_copilot.extract import ExtractError, kind_of, ocr
from meeting_copilot.extract.worker import Extractor
from meeting_copilot.folders import Folder, FolderErrorCode, FolderReasonCode, get_folder
from meeting_copilot.folders.scan import Scan, Seen, open_beneath, open_root, scan_folder
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.reader import OcrCache, ReadResult, hash_fd, read_file
from meeting_copilot.kb.store import MAX_NAME_CHARS, save_folder_document
from meeting_copilot.workspace import SHARED

log = logging.getLogger(__name__)

# Failures that may pass (the worker was too slow under load, or crashed): the file is read
# again on later passes, up to MAX_ATTEMPTS times in a row; others wait for an edit.
TRANSIENT_CODES = frozenset({"timeout", "crashed"})
MAX_ATTEMPTS = 3

NO_OCR_REASON = "waiting for text recognition: needs macOS and the ocr extra (uv sync --extra ocr)"
OCR_OFF_REASON = "waiting for text recognition: turned off (MC_FOLDERS_OCR=false)"


@dataclass(frozen=True)
class SyncOptions:
    max_files: int = 20_000
    ocr: bool = True
    ocr_max_pages: int = 30
    settle_s: float = 2.0
    retry_failed: bool = False  # read files that failed before, though unchanged


@dataclass
class SyncReport:
    folder_id: int
    path: str
    error: str | None = None  # the folder could not be read at all; nothing was changed
    error_code: str | None = None
    files: int = 0  # supported files the walk found
    unchanged: int = 0
    added: int = 0  # new content parsed and embedded
    updated: int = 0  # an existing path with new content, parsed and embedded
    linked: int = 0  # renamed, copied or known content: linked without parsing
    touched: int = 0  # modification time changed, content did not
    removed: int = 0
    skipped: int = 0
    failed: int = 0
    pending: int = 0  # still being written, or changed during the pass: next time
    ocr_pages: int = 0  # pages recognised during this pass
    ocr_waiting: int = 0  # files still waiting for recognition
    chunks: int = 0  # chunks embedded during this pass
    bytes_hashed: int = 0
    seconds: float = 0.0
    complete: bool = True
    problems: list[tuple[str, str]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.linked or self.removed or self.ocr_pages)

    def summary(self) -> str:
        if self.error:
            return f"error: {self.error}"
        parts = [
            f"{self.files} files",
            f"{self.added} new",
            f"{self.updated} changed",
            f"{self.linked} renamed/copied",
            f"{self.removed} removed",
            f"{self.unchanged + self.touched} unchanged",
        ]
        if self.skipped or self.failed:
            parts.append(f"{self.skipped} skipped, {self.failed} failed")
        if self.ocr_pages or self.ocr_waiting:
            parts.append(f"{self.ocr_pages} pages recognised, {self.ocr_waiting} files waiting")
        if self.pending:
            parts.append(f"{self.pending} still being written")
        return ", ".join(parts) + f" in {self.seconds:.2f} s"


_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def display_name(folder_path: str, rel_path: str) -> str:
    """What a folder's document is called in results and citations: the folder's own name
    and the path inside it ("Документы/Проект/roadmap.pptx"), never the absolute path.
    Too long a path keeps its end: the file name says the most."""
    name = _CONTROL.sub("", f"{Path(folder_path).name}/{rel_path}")
    return name if len(name) <= MAX_NAME_CHARS else "…" + name[-(MAX_NAME_CHARS - 1) :]


def _excluded(folder_path: str, data_dir: Path | None) -> frozenset[str]:
    if data_dir is None:
        return frozenset()
    try:
        rel = data_dir.expanduser().resolve().relative_to(Path(folder_path))
    except ValueError:
        return frozenset()
    return frozenset({rel.as_posix()}) if rel.parts else frozenset()


def _upsert(
    conn: sqlite3.Connection,
    folder_id: int,
    seen: Seen,
    *,
    status: str,
    sha256: str | None = None,
    document_id: int | None = None,
    reason: str | None = None,
    reason_code: str | None = None,
    ocr_pending: int = 0,
    size: int | None = None,
    attempts: int = 0,
) -> None:
    conn.execute(
        "INSERT INTO folder_files (folder_id, rel_path, kind, size_bytes, mtime_ns, sha256,"
        " document_id, status, reason, reason_code, ocr_pending, attempts)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (folder_id, rel_path) DO UPDATE SET kind = excluded.kind,"
        " size_bytes = excluded.size_bytes, mtime_ns = excluded.mtime_ns,"
        " sha256 = excluded.sha256, document_id = excluded.document_id,"
        " status = excluded.status, reason = excluded.reason,"
        " reason_code = excluded.reason_code,"
        " ocr_pending = excluded.ocr_pending, attempts = excluded.attempts,"
        " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        (
            folder_id,
            seen.rel_path,
            seen.kind,
            seen.size if size is None else size,
            seen.mtime_ns,
            sha256,
            document_id,
            status,
            reason,
            reason_code,
            ocr_pending,
            attempts,
        ),
    )


def _attempt(exc: ExtractError, before: int) -> tuple[int, str]:
    """(attempts to record, reason to show) after a failed read. A transient failure
    counts one more attempt; any other uses them all up at once."""
    if exc.code not in TRANSIENT_CODES:
        return MAX_ATTEMPTS, str(exc)
    attempts = before + 1
    if attempts < MAX_ATTEMPTS:
        return attempts, f"{exc} (attempt {attempts} of {MAX_ATTEMPTS}, tried again next pass)"
    return attempts, f"{exc} (failed {attempts} times in a row)"


def _status_of(
    result: ReadResult,
    document_id: int | None,
    recognizing: bool,
    *,
    ocr_enabled: bool = True,
) -> tuple[str, str | None, str | None]:
    notes = list(result.notes)
    if result.ocr_pending:
        if recognizing:
            notes.append("waiting for text recognition")
            code = FolderReasonCode.OCR_PENDING.value
        elif ocr_enabled:
            notes.append(NO_OCR_REASON)
            code = FolderReasonCode.NO_OCR.value
        else:
            notes.append(OCR_OFF_REASON)
            code = FolderReasonCode.OCR_DISABLED.value
        return "ocr", "; ".join(notes), code
    if document_id is None:
        notes.insert(0, "no text found")
        return "skipped", "; ".join(notes), FolderReasonCode.NO_TEXT.value
    if notes:
        code = (
            FolderReasonCode.OCR_PAGE_LIMIT.value
            if any(note.startswith("recognising the first ") for note in notes)
            else FolderReasonCode.HIDDEN_CONTENT.value
        )
        return "indexed", "; ".join(notes), code
    return "indexed", None, None


class _Pass:
    """One sync of one folder: the state shared by its steps."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: Embedder,
        extractor: Extractor,
        folder: Folder,
        options: SyncOptions,
        root_fd: int,
        stop: threading.Event | None,
    ) -> None:
        self.conn, self.embedder, self.extractor = conn, embedder, extractor
        self.folder, self.options, self.root_fd, self.stop = folder, options, root_fd, stop
        self.report = SyncReport(folder.id, folder.path)
        self.cache = OcrCache(conn, ocr.engine_id(extractor.ocr_languages))
        self._ocr_ok: bool | None = None

    def stopped(self) -> bool:
        return self.stop is not None and self.stop.is_set()

    def recognizer(self) -> bool:
        if self._ocr_ok is None:
            self._ocr_ok = self.options.ocr and self.extractor.ocr_available()
        return self._ocr_ok

    def name(self, rel_path: str) -> str:
        return display_name(self.folder.path, rel_path)

    # -- one file, text pass

    def file(self, seen: Seen, old: sqlite3.Row | None) -> None:
        r, limits = self.report, self.extractor.limits
        same_stat = old is not None and (old["size_bytes"], old["mtime_ns"], old["kind"]) == (
            seen.size,
            seen.mtime_ns,
            seen.kind,
        )
        retry = (
            old is not None
            and old["status"] == "failed"
            and (self.options.retry_failed or old["attempts"] < MAX_ATTEMPTS)
        )
        if same_stat and not retry:
            r.unchanged += 1
            return
        if seen.size > limits.max_bytes:
            with self.conn:
                _upsert(
                    self.conn,
                    self.folder.id,
                    seen,
                    status="skipped",
                    reason=f"larger than {limits.max_bytes // 2**20} MB",
                    reason_code=FolderReasonCode.TOO_LARGE.value,
                )
            r.skipped += 1
            return
        sha256: str | None = None
        try:
            with open_beneath(self.root_fd, seen) as fd:
                sha256, size = hash_fd(fd, limits.max_bytes)
                r.bytes_hashed += size
                if size != seen.size:
                    r.pending += 1  # written to while we read it
                    return
                if old is not None and old["sha256"] == sha256 and old["status"] != "failed":
                    with self.conn:  # touched (saved without changes, copied back): time only
                        self.conn.execute(
                            "UPDATE folder_files SET mtime_ns = ?, size_bytes = ?"
                            " WHERE folder_id = ? AND rel_path = ?",
                            (seen.mtime_ns, size, self.folder.id, seen.rel_path),
                        )
                    r.touched += 1
                    return
                again = old is not None and old["sha256"] == sha256  # retrying its own content
                if not again and self._link_known(seen, sha256):
                    r.linked += 1
                    return
                result = read_file(
                    fd,
                    seen.kind,
                    self.name(seen.rel_path),
                    sha256,
                    extractor=self.extractor,
                    recognize=False,  # scans are read after every typed document
                    cache=self.cache,
                    ocr_max_pages=self.options.ocr_max_pages,
                )
        except OSError:
            r.pending += 1  # gone or replaced since the walk: the next pass sees what is there
            return
        except ExtractError as exc:
            status = "skipped" if exc.code == "too_large" else "failed"
            same = old if old is not None and old["sha256"] == sha256 else None
            before = same["attempts"] if same is not None and same["status"] == "failed" else 0
            attempts, reason = _attempt(exc, before)
            with self.conn:
                _upsert(
                    self.conn,
                    self.folder.id,
                    seen,
                    status=status,
                    sha256=sha256,
                    # Same content read again (a retry): what was searchable stays so.
                    document_id=same["document_id"] if same is not None else None,
                    reason=reason,
                    reason_code=exc.code,
                    attempts=attempts,
                )
            r.skipped += status == "skipped"
            r.failed += status == "failed"
            r.problems.append((seen.rel_path, reason))
            return
        if self._store(seen, sha256, result, document_id=None) == "skipped":
            r.skipped += 1
        elif old is None:
            r.added += 1
        else:
            r.updated += 1

    def _link_known(self, seen: Seen, sha256: str) -> bool:
        """Content the knowledge base already has (a rename, a copy, an uploaded file):
        point the path at it. Its status (searchable, or waiting for OCR) comes along."""
        doc = self.conn.execute(
            "SELECT id FROM documents WHERE workspace = ? AND sha256 = ?", (SHARED, sha256)
        ).fetchone()
        twin = self.conn.execute(
            "SELECT status, reason, reason_code, ocr_pending, document_id FROM folder_files"
            " WHERE sha256 = ? AND status IN ('indexed', 'ocr')"
            " ORDER BY status = 'indexed' DESC LIMIT 1",
            (sha256,),
        ).fetchone()
        if doc is None and twin is None:
            return False
        status, reason, reason_code, pending = (
            ("indexed", None, None, 0) if twin is None else tuple(twin)[:4]
        )
        with self.conn:
            _upsert(
                self.conn,
                self.folder.id,
                seen,
                status=status,
                sha256=sha256,
                document_id=doc[0] if doc else None,
                reason=reason,
                reason_code=reason_code,
                ocr_pending=pending,
            )
        return True

    def _store(self, seen: Seen, sha256: str, result: ReadResult, document_id: int | None) -> str:
        """Embed and store what was read, link the file to it; returns the file's status."""
        recognizing = self.recognizer()
        folder_id = self.folder.id
        outcome = ""

        def link(conn: sqlite3.Connection, doc_id: int | None) -> None:
            nonlocal outcome
            status, reason, reason_code = _status_of(
                result, doc_id, recognizing, ocr_enabled=self.options.ocr
            )
            outcome = status
            _upsert(
                conn,
                folder_id,
                seen,
                status=status,
                sha256=sha256,
                document_id=doc_id,
                reason=reason,
                reason_code=reason_code,
                ocr_pending=result.ocr_pending,
            )
            # Copies of the same content waiting for this document get it as well.
            conn.execute(
                "UPDATE folder_files SET document_id = ?, status = ?, reason = ?,"
                " reason_code = ?, ocr_pending = ? WHERE sha256 = ? AND status = 'ocr'"
                " AND NOT (folder_id = ? AND rel_path = ?)",
                (
                    doc_id,
                    status,
                    reason,
                    reason_code,
                    result.ocr_pending,
                    sha256,
                    folder_id,
                    seen.rel_path,
                ),
            )

        if result.chunks:
            save_folder_document(
                self.conn,
                self.embedder,
                name=self.name(seen.rel_path),
                kind=seen.kind,
                sha256=sha256,
                size=seen.size,
                pages=result.pages,
                chunks=result.chunks,
                document_id=document_id,
                link=link,  # in the same transaction: no document is ever left unlinked
            )
            self.report.chunks += len(result.chunks)
        else:
            with self.conn:
                link(self.conn, document_id)
        return outcome

    # -- removals and names

    def remove_missing(self, scan: Scan, existing: dict[str, sqlite3.Row]) -> None:
        if not scan.complete:
            return  # what the walk did not reach is not gone
        links = set(scan.links)
        gone = [
            rel
            for rel in existing
            if rel not in scan.files and rel not in links and not scan.under_unreadable(rel)
        ]
        with self.conn:  # the triggers of migration 0007 release documents nobody holds
            self.conn.executemany(
                "DELETE FROM folder_files WHERE folder_id = ? AND rel_path = ?",
                [(self.folder.id, rel) for rel in gone],
            )
        self.report.removed = len(gone)

    def record_links(self, scan: Scan) -> None:
        with self.conn:
            for rel in scan.links:
                seen = Seen(rel, kind_of(rel) or "txt", 0, 0, 0, 0)
                _upsert(
                    self.conn,
                    self.folder.id,
                    seen,
                    status="skipped",
                    reason="symbolic link: not followed",
                    reason_code=FolderReasonCode.SYMLINK.value,
                )

    def rename_documents(self) -> None:
        """A document keeps the name of one of its paths: after a rename (the old path
        removed, the new one linked) it takes the new one. Uploaded documents keep the
        name they were uploaded with."""
        rows = self.conn.execute(
            "SELECT d.id, d.name, f.path, ff.rel_path FROM documents d"
            " JOIN folder_files ff ON ff.document_id = d.id JOIN folders f ON f.id = ff.folder_id"
            " WHERE d.uploaded = 0 AND d.id IN"
            " (SELECT document_id FROM folder_files WHERE folder_id = ?)",
            (self.folder.id,),
        ).fetchall()
        names: dict[int, tuple[str, list[str]]] = {}
        for doc_id, current, folder_path, rel in rows:
            names.setdefault(doc_id, (current, []))[1].append(display_name(folder_path, rel))
        updates = [
            (min(candidates), doc_id)
            for doc_id, (current, candidates) in names.items()
            if current not in candidates
        ]
        if updates:
            with self.conn:
                self.conn.executemany("UPDATE documents SET name = ? WHERE id = ?", updates)

    # -- recognition pass

    def recognize_waiting(self, scan: Scan) -> None:
        r = self.report
        rows = self.conn.execute(
            "SELECT * FROM folder_files WHERE folder_id = ? AND status = 'ocr'"
            " ORDER BY mtime_ns DESC",
            (self.folder.id,),
        ).fetchall()
        if not rows:
            return
        if not self.recognizer():
            reason = NO_OCR_REASON if self.options.ocr else OCR_OFF_REASON
            reason_code = (
                FolderReasonCode.NO_OCR.value
                if self.options.ocr
                else FolderReasonCode.OCR_DISABLED.value
            )
            with self.conn:
                self.conn.execute(
                    "UPDATE folder_files SET reason = ?, reason_code = ?"
                    " WHERE folder_id = ? AND status = 'ocr'",
                    (reason, reason_code, self.folder.id),
                )
            r.ocr_waiting = len(rows)
            return
        for row in rows:
            if self.stopped():
                break
            seen = scan.files.get(row["rel_path"])
            current = self.conn.execute(
                "SELECT status, document_id, attempts FROM folder_files"
                " WHERE folder_id = ? AND rel_path = ?",
                (self.folder.id, row["rel_path"]),
            ).fetchone()
            if current is None or current["status"] != "ocr":
                continue  # a copy of a document recognised a moment ago
            if seen is None or (seen.size, seen.mtime_ns) != (row["size_bytes"], row["mtime_ns"]):
                continue  # changed since: the next pass reads it from scratch
            try:
                with open_beneath(self.root_fd, seen) as fd:
                    result = read_file(
                        fd,
                        seen.kind,
                        self.name(seen.rel_path),
                        row["sha256"],
                        extractor=self.extractor,
                        recognize=True,
                        cache=self.cache,
                        ocr_max_pages=self.options.ocr_max_pages,
                    )
            except OSError:
                continue
            except ExtractError as exc:
                self._recognition_failed(seen, row, current, exc)
                continue
            r.ocr_pages += result.ocr_read_now
            doc = current["document_id"]
            if doc is None:
                known = self.conn.execute(
                    "SELECT id FROM documents WHERE workspace = ? AND sha256 = ?",
                    (SHARED, row["sha256"]),
                ).fetchone()
                doc = known[0] if known else None
            if self._store(seen, row["sha256"], result, document_id=doc) == "skipped":
                r.skipped += 1

    def _recognition_failed(
        self, seen: Seen, row: sqlite3.Row, current: sqlite3.Row, exc: ExtractError
    ) -> None:
        """Typed pages already searchable stay searchable: the document is kept, whatever
        happened to the scanned ones. A transient failure leaves the file waiting for the
        next pass; otherwise it is "failed", with its typed text (if any) still found."""
        r = self.report
        attempts, why = _attempt(exc, current["attempts"])
        reason = f"text recognition: {why}"
        r.problems.append((seen.rel_path, reason))
        if attempts < MAX_ATTEMPTS:
            with self.conn:
                self.conn.execute(
                    "UPDATE folder_files SET reason = ?, reason_code = ?, attempts = ?"
                    " WHERE folder_id = ? AND rel_path = ?",
                    (reason, exc.code, attempts, self.folder.id, seen.rel_path),
                )
            r.ocr_waiting += 1
            return
        if current["document_id"] is not None:
            reason += "; the typed pages stay searchable"
        with self.conn:
            _upsert(
                self.conn,
                self.folder.id,
                seen,
                status="failed",
                sha256=row["sha256"],
                document_id=current["document_id"],
                reason=reason,
                reason_code=FolderReasonCode.OCR_FAILED.value,
                attempts=attempts,
            )
        r.failed += 1

    def gc_ocr_cache(self) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM ocr_cache WHERE sha256 NOT IN"
                " (SELECT sha256 FROM folder_files WHERE sha256 IS NOT NULL)"
                " AND sha256 NOT IN (SELECT sha256 FROM documents)"
            )


def sync_folder(
    conn: sqlite3.Connection,
    embedder: Embedder,
    folder_id: int,
    extractor: Extractor,
    options: SyncOptions | None = None,
    *,
    data_dir: Path | None = None,
    clock: Callable[[], float] = time.time,
    stop: threading.Event | None = None,
) -> SyncReport:
    """Bring one folder's part of the index up to date. Safe to interrupt at any point:
    every file is its own transaction, and the next pass continues from what is stored."""
    options = options or SyncOptions()
    folder = get_folder(conn, folder_id)
    started = time.monotonic()
    try:
        root_fd = open_root(folder.path)
    except OSError as exc:
        report = SyncReport(
            folder.id,
            folder.path,
            error=f"folder unavailable ({exc.strerror})",
            error_code=FolderErrorCode.FOLDER_UNAVAILABLE.value,
        )
        with conn:
            conn.execute(
                "UPDATE folders SET error = ?, error_code = ? WHERE id = ?",
                (report.error, report.error_code, folder.id),
            )
        return report
    run = _Pass(conn, embedder, extractor, folder, options, root_fd, stop)
    r = run.report
    try:
        scan = scan_folder(
            root_fd, max_files=options.max_files, exclude=_excluded(folder.path, data_dir)
        )
        r.files, r.complete = len(scan.files), scan.complete
        existing = {
            row["rel_path"]: row
            for row in conn.execute("SELECT * FROM folder_files WHERE folder_id = ?", (folder.id,))
        }
        now_ns = int(clock() * 1e9)
        settle_ns = int(options.settle_s * 1e9)
        for seen in sorted(scan.files.values(), key=lambda s: -s.mtime_ns):  # newest first
            if run.stopped():
                break
            if 0 <= now_ns - seen.mtime_ns < settle_ns:
                r.pending += 1
                continue
            run.file(seen, existing.get(seen.rel_path))
        if not run.stopped():
            run.record_links(scan)
            run.remove_missing(scan, existing)
            run.rename_documents()
            run.recognize_waiting(scan)
            run.gc_ocr_cache()
    finally:
        os.close(root_fd)
    r.seconds = time.monotonic() - started
    if not run.stopped():
        error = (
            None
            if scan.complete
            else (f"more than {options.max_files} files: not all were read, nothing was removed")
        )
        error_code = None if scan.complete else FolderErrorCode.FILE_LIMIT_REACHED.value
        with conn:
            conn.execute(
                "UPDATE folders SET synced_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),"
                " sync_ms = ?, error = ?, error_code = ? WHERE id = ?",
                (round(r.seconds * 1000), error, error_code, folder.id),
            )
        r.error = None
    log.info("folder #%s %s: %s", folder.id, folder.path, r.summary())
    return r


def options_from(settings) -> SyncOptions:
    """Sync options from ``config.Settings`` (MC_FOLDERS_*)."""
    return SyncOptions(
        max_files=settings.folders_max_files,
        ocr=settings.folders_ocr,
        ocr_max_pages=settings.folders_ocr_max_pages,
    )


def extractor_from(settings) -> Extractor:
    """The parsing worker with the limits of ``config.Settings``."""
    from meeting_copilot.extract import Limits

    return Extractor(
        Limits(max_bytes=settings.folders_max_file_mb * 2**20),
        timeout_s=settings.folders_parse_timeout_s,
        ocr_languages=tuple(settings.folders_ocr_languages.split(",")),
    )
