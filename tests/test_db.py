import sqlite3

import pytest

from meeting_copilot.db import (
    available_migrations,
    connect,
    delete_in_workspace,
    migrate,
    open_db,
    row_by_id,
    schema_version,
)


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


# --------------------------------------------------------------- audit F01: no id reuse


@pytest.mark.parametrize(
    ("table", "insert"),
    [
        (
            "meetings",
            "INSERT INTO meetings (title, source, started_at, stt_engine, language)"
            " VALUES ('m', 'file', '2026-01-01', 'fake', 'ru')",
        ),
        (
            "documents",
            "INSERT INTO documents (name, kind, sha256, size_bytes)"
            " VALUES ('d.md', 'md', hex(randomblob(8)), 1)",
        ),
        ("llm_reservations", "INSERT INTO llm_reservations (amount_usd) VALUES (0.01)"),
    ],
)
def test_a_deleted_id_is_never_handed_out_again(table, insert):
    """Without AUTOINCREMENT SQLite gives the next row max(id) + 1: after the newest row is
    deleted, a new row (maybe in another visitor's sandbox) would get the same id."""
    conn = open_db(":memory:")
    conn.execute(insert)
    newest = conn.execute(insert).lastrowid
    conn.execute(f"DELETE FROM {table} WHERE id = ?", (newest,))  # noqa: S608
    assert conn.execute(insert).lastrowid > newest


def test_a_deleted_chunk_id_is_never_handed_out_again():
    conn = open_db(":memory:")
    doc = conn.execute(
        "INSERT INTO documents (name, kind, sha256, size_bytes) VALUES ('d.md', 'md', 'h', 1)"
    ).lastrowid
    insert = "INSERT INTO chunks (document_id, ordinal, text, search_text) VALUES (?, ?, 't', 't')"
    conn.execute(insert, (doc, 0))
    newest = conn.execute(insert, (doc, 1)).lastrowid
    conn.execute("DELETE FROM chunks WHERE id = ?", (newest,))
    assert conn.execute(insert, (doc, 2)).lastrowid > newest


def test_migration_6_keeps_rows_search_rows_and_triggers(tmp_path):
    conn = connect(tmp_path / "v5.sqlite3")
    for version, _name, sql in available_migrations()[:5]:
        conn.executescript(sql)
        conn.execute(f"PRAGMA user_version = {version}")
    conn.executescript(
        """
        INSERT INTO meetings (id, title, source, started_at, stt_engine, language, workspace)
            VALUES (4, 'Планёрка', 'file', '2026-01-01', 'fake', 'ru', 'shared');
        INSERT INTO segments (meeting_id, channel, t_start, t_end, text, text_raw)
            VALUES (4, 'me', 0, 1, 'релиз', 'релиз');
        INSERT INTO meeting_summaries (meeting_id, provider, model, content)
            VALUES (4, 'fake', 'fake', '{}');
        INSERT INTO documents (id, workspace, name, kind, sha256, size_bytes)
            VALUES (9, 'ab', 'a.md', 'md', 'h', 1);
        INSERT INTO chunks (id, document_id, workspace, ordinal, text, search_text)
            VALUES (12, 9, 'ab', 0, 'деплой', 'деплой');
        INSERT INTO chunks_fts (rowid, stems) VALUES (12, 'деплой');
        INSERT INTO chunk_vectors (chunk_id, vector) VALUES (12, x'00000000');
        INSERT INTO llm_reservations (id, amount_usd) VALUES (5, 0.5);
        """
    )
    conn.commit()

    assert migrate(conn) == len(available_migrations())
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("SELECT title, workspace FROM meetings WHERE id = 4").fetchone()[:] == (
        "Планёрка",
        "shared",
    )
    assert conn.execute("SELECT COUNT(*) FROM segments WHERE meeting_id = 4").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM meeting_summaries").fetchone()[0] == 1
    assert conn.execute("SELECT id, workspace FROM chunks").fetchall()[0][:] == (12, "ab")
    assert (
        conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'деплой'").fetchall()[0][
            0
        ]
        == 12
    )
    assert conn.execute("SELECT amount_usd FROM llm_reservations WHERE id = 5").fetchone()[0] == 0.5
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_sequence")}
    assert {"meetings", "documents", "chunks", "llm_reservations"} <= tables
    # The rebuilt chunks table has its triggers again, and foreign keys still cascade.
    version = conn.execute("SELECT value FROM kb_meta WHERE key = 'index_version'").fetchone()[0]
    with conn:
        conn.execute("DELETE FROM documents WHERE id = 9")
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0] == 0
    new = conn.execute("SELECT value FROM kb_meta WHERE key = 'index_version'").fetchone()[0]
    assert int(new) > int(version)
    with conn:
        conn.execute("DELETE FROM meetings WHERE id = 4")
    assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM meeting_summaries").fetchone()[0] == 0


def test_rows_by_id_only_in_workspace_tables():
    conn = open_db(":memory:")
    meeting = _meeting(conn)
    conn.execute("UPDATE meetings SET workspace = 'a' WHERE id = ?", (meeting,))
    assert row_by_id(conn, "meetings", meeting)["workspace"] == "a"
    assert row_by_id(conn, "meetings", meeting + 1) is None
    assert not delete_in_workspace(conn, "meetings", meeting, "b")  # changed hands: kept
    assert delete_in_workspace(conn, "meetings", meeting, "a")
    assert row_by_id(conn, "meetings", meeting) is None
    for call in (
        lambda: row_by_id(conn, "segments", 1),
        lambda: delete_in_workspace(conn, "llm_usage", 1, "a"),
    ):
        with pytest.raises(ValueError, match="not a workspace table"):
            call()


def test_migration_12_knows_which_drafts_were_edited(tmp_path):
    conn = connect(tmp_path / "v11.sqlite3")
    for version, _name, sql in available_migrations()[:11]:
        conn.executescript(sql)
        conn.execute(f"PRAGMA user_version = {version}")
    conn.executescript(
        """
        INSERT INTO meetings (id, title, source, started_at, stt_engine, language)
            VALUES (1, 'Планёрка', 'file', '2026-01-01', 'fake', 'ru');
        INSERT INTO action_item_issues
            (meeting_id, task_key, item_index, title, body, repo, status, created_at, updated_at)
            VALUES (1, 'a', 0, 't', 'b', 'o/r', 'draft', '2026-01-01', '2026-01-01'),
                   (1, 'b', 1, 't', 'b', 'o/r', 'draft', '2026-01-01', '2026-01-02');
        """
    )
    conn.commit()
    assert migrate(conn) == len(available_migrations())
    rows = conn.execute("SELECT task_key, edited, quote FROM action_item_issues ORDER BY id")
    assert [tuple(r) for r in rows] == [("a", 0, None), ("b", 1, None)]
