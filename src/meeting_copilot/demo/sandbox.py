"""Anonymous demo visitors and their sandboxes.

There is no login. The first response gives the browser a cookie ``mc_visitor`` holding a
random 128-bit visitor id and an HMAC of it under ``MC_DEMO_SECRET``. The id names the
visitor's workspace: uploads go there, and only the archive and that workspace are visible.

Why the HMAC: the server only accepts ids it issued itself, so a visitor cannot pick an id
(another visitor's, or the word "shared" to write into the archive). Throwing the cookie
away simply starts a new, empty sandbox, which is fine: limits that matter are per IP too.

Sandboxes live ``MC_DEMO_SANDBOX_TTL_HOURS``: the sweeper deletes older visitor meetings
and documents (their chunks, vectors and summaries go with them by ON DELETE CASCADE).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import sqlite3
import threading
from pathlib import Path

from meeting_copilot.db import connect
from meeting_copilot.workspace import SHARED, is_sandbox

log = logging.getLogger("meeting_copilot.demo")

COOKIE = "mc_visitor"
SWEEP_EVERY_S = 600.0


def sandbox_counts(conn: sqlite3.Connection, workspace: str) -> tuple[int, int]:
    """(documents, search chunks) in one workspace."""
    row = conn.execute(
        "SELECT (SELECT COUNT(*) FROM documents WHERE workspace = ?),"
        " (SELECT COUNT(*) FROM chunks WHERE workspace = ?)",
        (workspace, workspace),
    ).fetchone()
    return row[0], row[1]


def visitors_chunks(conn: sqlite3.Connection) -> int:
    """Search chunks in all visitors' sandboxes together (the archive not counted)."""
    return conn.execute("SELECT COUNT(*) FROM chunks WHERE workspace != ?", (SHARED,)).fetchone()[0]


def new_visitor_id() -> str:
    return secrets.token_hex(16)


def _mac(secret: str, visitor_id: str) -> str:
    return hmac.new(secret.encode(), visitor_id.encode(), hashlib.sha256).hexdigest()


def sign_visitor(secret: str, visitor_id: str) -> str:
    return f"{visitor_id}.{_mac(secret, visitor_id)}"


def verify_visitor(secret: str, cookie: str | None) -> str | None:
    """The visitor id from a cookie value, or None if it is missing, malformed or forged."""
    if not cookie or cookie.count(".") != 1:
        return None
    visitor_id, mac = cookie.split(".")
    if not is_sandbox(visitor_id):
        return None
    return visitor_id if hmac.compare_digest(mac, _mac(secret, visitor_id)) else None


def sweep_expired(conn: sqlite3.Connection, ttl_hours: int) -> tuple[int, int]:
    """Delete visitor meetings and documents older than the TTL; old quota rows too.
    Returns (meetings, documents) deleted. The shared archive is never touched."""
    cutoff = f"-{int(ttl_hours)} hours"
    with conn:
        meetings = conn.execute(
            "DELETE FROM meetings WHERE workspace != ?"
            " AND created_at < strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)",
            (SHARED, cutoff),
        ).rowcount
        documents = conn.execute(
            "DELETE FROM documents WHERE workspace != ?"
            " AND created_at < strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)",
            (SHARED, cutoff),
        ).rowcount
        conn.execute("DELETE FROM demo_quota WHERE day < date('now', '-2 days')")
    return meetings, documents


class Sweeper:
    """Runs ``sweep_expired`` at start-up and then every few minutes in a daemon thread."""

    def __init__(self, db_path: Path, ttl_hours: int, every_s: float = SWEEP_EVERY_S):
        self.db_path = db_path
        self.ttl_hours = ttl_hours
        self.every_s = every_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="demo-sweeper")

    def start(self) -> Sweeper:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def sweep_once(self) -> tuple[int, int]:
        conn = connect(self.db_path, check_same_thread=False)
        try:
            return sweep_expired(conn, self.ttl_hours)
        finally:
            conn.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                meetings, documents = self.sweep_once()
                if meetings or documents:
                    log.info("sandbox sweep: %d meetings, %d documents", meetings, documents)
            except Exception:  # a failed sweep must not kill the thread; retried next time
                log.exception("sandbox sweep failed")
            self._stop.wait(self.every_s)
