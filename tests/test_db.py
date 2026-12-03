import sqlite3

import pytest

from meeting_copilot.db import available_migrations, connect, migrate, open_db, schema_version


def test_fresh_database_is_migrated_to_latest():
    conn = open_db(":memory:")
    assert schema_version(conn) == len(available_migrations()) >= 1
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"meetings", "segments"} <= tables


def test_migrate_is_idempotent():
    conn = connect(":memory:")
    first = migrate(conn)
    assert migrate(conn) == first


def test_database_newer_than_code_is_refused():
    conn = connect(":memory:")
    conn.execute("PRAGMA user_version = 999")
    with pytest.raises(RuntimeError, match="newer"):
        migrate(conn)


def test_file_database_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "db.sqlite3"
    open_db(path).close()
    assert path.exists()


def _meeting(conn) -> int:
    cur = conn.execute(
        "INSERT INTO meetings (title, source, started_at, stt_engine, language)"
        " VALUES ('t', 'file', '2026-12-01T00:00:00+00:00', 'fake', 'ru')"
    )
    return cur.lastrowid


def test_segments_are_deleted_with_their_meeting():
    conn = open_db(":memory:")
    mid = _meeting(conn)
    conn.execute(
        "INSERT INTO segments (meeting_id, channel, t_start, t_end, text, text_raw)"
        " VALUES (?, 'me', 0, 1, 'a', 'a')",
        (mid,),
    )
    conn.execute("DELETE FROM meetings WHERE id = ?", (mid,))
    assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("channel", "t_start", "t_end"),
    [("robot", 0, 1), ("me", 2, 1), ("me", -1, 1)],
)
def test_segment_constraints(channel, t_start, t_end):
    conn = open_db(":memory:")
    mid = _meeting(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO segments (meeting_id, channel, t_start, t_end, text, text_raw)"
            " VALUES (?, ?, ?, ?, 'a', 'a')",
            (mid, channel, t_start, t_end),
        )


def test_segment_needs_existing_meeting():
    conn = open_db(":memory:")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO segments (meeting_id, channel, t_start, t_end, text, text_raw)"
            " VALUES (12345, 'me', 0, 1, 'a', 'a')"
        )


def test_statement_splitter_keeps_trigger_bodies_whole():
    from meeting_copilot.db import _split_statements

    sql = (
        "-- comment; with a semicolon\n"
        "CREATE TABLE t (x TEXT DEFAULT 'a;b');\n"
        "CREATE TRIGGER tr AFTER INSERT ON t BEGIN\n"
        "    UPDATE t SET x = 'c';\n"
        "    DELETE FROM t WHERE x = 'd';\n"
        "END;\n"
    )
    statements = _split_statements(sql)
    assert len(statements) == 2
    assert statements[1].startswith("CREATE TRIGGER") and statements[1].endswith("END;")


def test_incomplete_statement_is_an_error():
    from meeting_copilot.db import _split_statements

    with pytest.raises(RuntimeError, match="Incomplete"):
        _split_statements("CREATE TABLE t (x TEXT")


def test_migration_5_rebuilds_documents_without_losing_chunks(tmp_path):
    """0005 rebuilds the documents table; with foreign keys on, its DROP would cascade."""
    conn = connect(tmp_path / "v4.sqlite3")
    for version, _name, sql in available_migrations()[:4]:
        conn.executescript(sql)
        conn.execute(f"PRAGMA user_version = {version}")
    conn.execute(
        "INSERT INTO documents (id, name, kind, sha256, size_bytes)"
        " VALUES (7, 'a.md', 'md', 'h', 1)"
    )
    conn.execute(
        "INSERT INTO chunks (id, document_id, ordinal, text, search_text)"
        " VALUES (3, 7, 0, 't', 't')"
    )
    conn.execute("INSERT INTO chunk_vectors (chunk_id, vector) VALUES (3, x'00000000')")
    conn.commit()

    assert migrate(conn) == len(available_migrations())
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1  # restored afterwards
    assert conn.execute("SELECT workspace FROM documents WHERE id = 7").fetchone()[0] == "shared"
    assert [tuple(r) for r in conn.execute("SELECT document_id, workspace FROM chunks")] == [
        (7, "shared")
    ]
    assert conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0] == 1
    # The same file may now exist once per workspace, still only once within one.
    conn.execute(
        "INSERT INTO documents (workspace, name, kind, sha256, size_bytes)"
        " VALUES ('ab' || hex(randomblob(15)), 'a.md', 'md', 'h', 1)"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO documents (name, kind, sha256, size_bytes) VALUES ('b.md', 'md', 'h', 1)"
        )
    # Foreign keys are enforced again: deleting the document still cascades to its chunks.
    conn.execute("DELETE FROM documents WHERE id = 7")
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0


def test_migration_with_a_broken_foreign_key_is_rolled_back(tmp_path, monkeypatch):
    import meeting_copilot.db as db

    real = db.available_migrations()
    bad = (
        len(real) + 1,
        "9999_bad.sql",
        "INSERT INTO segments (meeting_id, channel, t_start,"
        " t_end, text, text_raw) VALUES (424242, 'me', 0, 1, 'x', 'x');",
    )
    monkeypatch.setattr(db, "available_migrations", lambda: [*real, bad])
    conn = connect(tmp_path / "x.sqlite3")
    with pytest.raises(RuntimeError, match="broken foreign key"):
        migrate(conn)
    assert schema_version(conn) == len(real)
    assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 0
