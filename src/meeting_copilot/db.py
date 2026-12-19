"""SQLite connection and a minimal forward-only migration runner.

The schema version is kept in ``PRAGMA user_version``. Migrations are the numbered
``migrations/NNNN_*.sql`` files shipped inside the package; each runs in its own
transaction, so a failed migration leaves the database at the previous version.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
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


def inserted_id(cur: sqlite3.Cursor) -> int:
    """The id of the row the INSERT on ``cur`` just added."""
    if cur.lastrowid is None:
        raise RuntimeError("the INSERT added no row")
    return cur.lastrowid


# Tables whose rows carry a workspace and are read or deleted by id from the web API.
WORKSPACE_TABLES = frozenset({"documents", "meetings"})


def row_by_id(conn: sqlite3.Connection, table: str, row_id: int) -> sqlite3.Row | None:
    """The whole row of a ``WORKSPACE_TABLES`` table, whoever owns it: the caller checks."""
    if table not in WORKSPACE_TABLES:
        raise ValueError(f"not a workspace table: {table}")
    return conn.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()  # noqa: S608


def delete_in_workspace(conn: sqlite3.Connection, table: str, row_id: int, workspace: str) -> bool:
    """Delete the row if it is still in ``workspace``: an id checked a moment ago may have
    changed hands since. False when nothing was deleted."""
    if table not in WORKSPACE_TABLES:
        raise ValueError(f"not a workspace table: {table}")
    with conn:
        cur = conn.execute(
            f"DELETE FROM {table} WHERE id = ? AND workspace = ?",  # noqa: S608
            (row_id, workspace),
        )
    return cur.rowcount > 0


@contextmanager
def read_snapshot(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Several SELECTs that see one consistent state of the database (a deferred read
    transaction; with WAL, writes by other connections stay invisible until it ends).
    For reads only: it ends with a rollback."""
    conn.execute("BEGIN DEFERRED")
    try:
        yield conn
    finally:
        conn.rollback()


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
    pending = migrations[current:]
    if not pending:
        return current
    # Foreign keys off while migrating: rebuilding a table (the only way to change a
    # constraint in SQLite) drops the old one, and with foreign keys on that DROP would
    # cascade-delete every row that references it. Integrity is checked before each commit.
    foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        for version, name, sql in pending:
            # executescript() would commit on its own; one explicit transaction per file.
            conn.execute("BEGIN")
            try:
                for statement in _split_statements(sql):
                    conn.execute(statement)
                broken = conn.execute("PRAGMA foreign_key_check").fetchall()
                if broken:
                    raise RuntimeError(f"{name} leaves {len(broken)} broken foreign key(s)")
                conn.execute(f"PRAGMA user_version = {version:d}")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
    finally:
        conn.execute(f"PRAGMA foreign_keys = {'ON' if foreign_keys else 'OFF'}")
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
