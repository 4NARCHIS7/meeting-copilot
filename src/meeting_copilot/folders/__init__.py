"""Connected folders: folders on this computer that the knowledge base keeps in step with.

A folder is connected from the command line (``mc folders add``), never from the web UI
or in demo mode. ``sync`` brings the index up to date (added, changed, renamed, deleted
files); ``watch`` runs it when the file system reports a change. ADR 0007 explains the
design; the data model is in migration 0007.
"""

from __future__ import annotations

import sqlite3
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from meeting_copilot.db import inserted_id

# Never connected: the whole disk, system locations, and folders that hold everything.
_SYSTEM_PREFIXES = (
    "/System",
    "/bin",
    "/sbin",
    "/usr",
    "/etc",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/var",
    "/private",
    "/Library",
    "/Applications",
    "/opt",
    "/cores",
    "/run",
    "/snap",
)
_TOO_BROAD = ("/", "/Users", "/home", "/Volumes", "/mnt", "/media")


class FolderError(RuntimeError):
    pass


class FolderReasonCode(StrEnum):
    TOO_LARGE = "too_large"
    SYMLINK = "symlink"
    NO_TEXT = "no_text"
    NO_OCR = "no_ocr"
    OCR_DISABLED = "ocr_disabled"
    OCR_PENDING = "ocr_pending"
    OCR_PAGE_LIMIT = "ocr_page_limit"
    HIDDEN_CONTENT = "hidden_content"
    UNSUPPORTED = "unsupported"
    ENCRYPTED = "encrypted"
    DAMAGED = "damaged"
    TIMEOUT = "timeout"
    CRASHED = "crashed"
    OCR_FAILED = "ocr_failed"


class FolderErrorCode(StrEnum):
    FOLDER_UNAVAILABLE = "folder_unavailable"
    FILE_LIMIT_REACHED = "file_limit_reached"


@dataclass(frozen=True)
class Folder:
    id: int
    path: str
    synced_at: str | None
    sync_ms: int | None
    error: str | None
    error_code: str | None = None

    @property
    def name(self) -> str:
        return Path(self.path).name or self.path


def _row(r: sqlite3.Row) -> Folder:
    keys = set(r.keys())
    return Folder(
        r["id"],
        r["path"],
        r["synced_at"],
        r["sync_ms"],
        r["error"],
        r["error_code"] if "error_code" in keys else None,
    )


def _inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def check_path(path: Path, *, data_dir: Path) -> Path:
    """The folder to connect, resolved (links followed once, here, under the user's eyes;
    never again while indexing). FolderError when it must not be connected."""
    try:
        resolved = path.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise FolderError(f"No such folder: {path}") from exc
    if not resolved.is_dir():
        raise FolderError(f"Not a folder: {resolved}")
    text = str(resolved)
    home = Path.home().resolve()
    if text in _TOO_BROAD or resolved == home:
        raise FolderError(f"{resolved}: too broad; pick a folder of documents inside it")
    if any(text == p or text.startswith(p + "/") for p in _SYSTEM_PREFIXES):
        # Temporary folders live under /private on macOS: a folder inside one is allowed.
        temps = {Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve()}  # noqa: S108
        in_temp = any(_inside(resolved, t) and resolved != t for t in temps)
        if not (_inside(resolved, home) or in_temp):
            raise FolderError(f"{resolved}: a system folder cannot be connected")
    data = data_dir.expanduser().resolve()
    if _inside(resolved, data):
        raise FolderError(f"{resolved}: this is Meeting Copilot's own data folder")
    return resolved


def add_folder(conn: sqlite3.Connection, path: Path, *, data_dir: Path) -> Folder:
    resolved = check_path(path, data_dir=data_dir)
    for other in list_folders(conn):
        other_path = Path(other.path)
        if _inside(resolved, other_path) or _inside(other_path, resolved):
            raise FolderError(f"{resolved} overlaps connected folder #{other.id} {other.path}")
    with conn:
        cur = conn.execute("INSERT INTO folders (path) VALUES (?)", (str(resolved),))
    return get_folder(conn, inserted_id(cur))


def list_folders(conn: sqlite3.Connection) -> list[Folder]:
    return [_row(r) for r in conn.execute("SELECT * FROM folders ORDER BY id")]


def get_folder(conn: sqlite3.Connection, folder_id: int) -> Folder:
    row = conn.execute("SELECT * FROM folders WHERE id = ?", (folder_id,)).fetchone()
    if row is None:
        raise FolderError(f"Folder #{folder_id} is not connected")
    return _row(row)


def find_folder(conn: sqlite3.Connection, ref: str) -> Folder:
    """A folder by its number or its path (as given to ``add``, or resolved)."""
    if ref.isdigit():
        return get_folder(conn, int(ref))
    candidates = {ref, str(Path(ref).expanduser())}
    with suppress(OSError, RuntimeError):
        candidates.add(str(Path(ref).expanduser().resolve()))
    for folder in list_folders(conn):
        if folder.path in candidates:
            return folder
    raise FolderError(f"Folder {ref} is not connected (see mc folders list)")


def remove_folder(conn: sqlite3.Connection, folder_id: int) -> dict[str, int]:
    """Disconnect a folder: its files leave the index (the files themselves stay where
    they are). Documents another folder or an upload also holds stay too."""
    get_folder(conn, folder_id)
    count = lambda sql, *a: conn.execute(sql, a).fetchone()[0]  # noqa: E731
    files = count("SELECT COUNT(*) FROM folder_files WHERE folder_id = ?", folder_id)
    before = count("SELECT COUNT(*) FROM documents")
    with conn:  # ON DELETE CASCADE to folder_files, whose trigger releases the documents
        conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
    return {"files": files, "documents": before - count("SELECT COUNT(*) FROM documents")}


def folder_stats(conn: sqlite3.Connection, folder_id: int) -> dict[str, Any]:
    """Counts for the CLI and the UI: files by status, pages waiting for recognition,
    documents and search chunks."""
    by_status = dict(
        conn.execute(
            "SELECT status, COUNT(*) FROM folder_files WHERE folder_id = ? GROUP BY status",
            (folder_id,),
        ).fetchall()
    )
    row = conn.execute(
        "SELECT COALESCE(SUM(ocr_pending), 0), COUNT(DISTINCT document_id),"
        " COALESCE(SUM(size_bytes), 0) FROM folder_files WHERE folder_id = ?",
        (folder_id,),
    ).fetchone()
    chunks = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE document_id IN"
        " (SELECT document_id FROM folder_files WHERE folder_id = ?)",
        (folder_id,),
    ).fetchone()[0]
    return {
        "indexed": by_status.get("indexed", 0),
        "ocr": by_status.get("ocr", 0),
        "skipped": by_status.get("skipped", 0),
        "failed": by_status.get("failed", 0),
        "ocr_pages_pending": row[0],
        "documents": row[1],
        "bytes": row[2],
        "chunks": chunks,
    }


def problem_files(conn: sqlite3.Connection, folder_id: int, limit: int = 200) -> list[dict]:
    """Files that are not (fully) searchable, with the reason: for `mc folders show`."""
    rows = conn.execute(
        "SELECT rel_path, kind, status, reason, reason_code, ocr_pending, attempts"
        " FROM folder_files"
        " WHERE folder_id = ? AND (status != 'indexed' OR reason IS NOT NULL"
        " OR reason_code IS NOT NULL)"
        " ORDER BY status, rel_path LIMIT ?",
        (folder_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]
