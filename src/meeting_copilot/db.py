"""SQLite connection and a minimal forward-only migration runner.

The schema version is kept in ``PRAGMA user_version``. Migrations are the numbered
``migrations/NNNN_*.sql`` files shipped inside the package; each runs in its own
transaction, so a failed migration leaves the database at the previous version.
"""

from __future__ import annotations

import re
import sqlite3
from importlib import resources
from pathlib import Path

_MIGRATION_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


def connect(path: Path | str, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open SQLite with foreign keys on. ``check_same_thread=False`` is for a connection that
    is used by one request at a time but may hop between worker threads (streaming)."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")  # readers do not block the writer
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def available_migrations() -> list[tuple[int, str, str]]:
    """Return ``(version, file_name, sql)`` sorted by version."""
    found = []
    for entry in resources.files("meeting_copilot.migrations").iterdir():
        match = _MIGRATION_NAME.match(entry.name)
        if match:
            found.append((int(match.group(1)), entry.name, entry.read_text(encoding="utf-8")))
    found.sort()
    versions = [v for v, _, _ in found]
    if versions != list(range(1, len(versions) + 1)):
        raise RuntimeError(f"Migrations must be numbered 0001, 0002, ... without gaps: {versions}")
    return found


def schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations; return the resulting schema version."""
    current = schema_version(conn)
    migrations = available_migrations()
    if current > len(migrations):
        raise RuntimeError(
            f"Database schema v{current} is newer than this code (v{len(migrations)})"
        )
    for version, _name, sql in migrations[current:]:
        # executescript() would commit on its own; wrap each file in one explicit transaction.
        conn.execute("BEGIN")
        try:
            for statement in _split_statements(sql):
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {version:d}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return schema_version(conn)


def _split_statements(sql: str) -> list[str]:
    """Split a migration file into statements, line by line.

    ``sqlite3.complete_statement`` understands quotes, comments and CREATE TRIGGER ...
    BEGIN ... END bodies, so semicolons inside them do not end a statement.
    (executescript() would do the splitting too, but it commits on its own and would
    break the one-transaction-per-migration guarantee.)
    """
    statements, buffer = [], ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            if _has_code(buffer):
                statements.append(buffer.strip())
            buffer = ""
    if _has_code(buffer):
        raise RuntimeError(f"Incomplete SQL statement at the end of a migration: {buffer!r}")
    return statements


def _has_code(sql: str) -> bool:
    return any(line.split("--", 1)[0].strip(" ;\t\r\n") for line in sql.splitlines())


def open_db(path: Path | str, *, check_same_thread: bool = True) -> sqlite3.Connection:
    conn = connect(path, check_same_thread=check_same_thread)
    migrate(conn)
    return conn
