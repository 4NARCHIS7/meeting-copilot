-- Security audit F01: ids are never reused.
--
-- `INTEGER PRIMARY KEY` hands out max(id) + 1, so after the newest meeting, document, chunk
-- or budget reservation is deleted, the next one gets the same id. A request that checked
-- "id 7 is in my sandbox" and then reads or deletes id 7 could reach another visitor's new
-- object; a model call whose reservation expired could delete someone else's. With
-- AUTOINCREMENT, SQLite remembers the largest id ever used (sqlite_sequence) and never
-- hands it out again. SQLite cannot add AUTOINCREMENT in place: each table is rebuilt with
-- its rows, ids, indexes and triggers (foreign keys are off while migrating, so the DROPs
-- cascade nothing; full-text rows and vectors keep pointing at the same chunk ids).

CREATE TABLE meetings_new (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title        TEXT    NOT NULL,
    source       TEXT    NOT NULL CHECK (source IN ('file', 'live')),
    source_name  TEXT,                       -- file name only, never an absolute path
    started_at   TEXT    NOT NULL,
    duration_s   REAL    CHECK (duration_s IS NULL OR duration_s >= 0),
    stt_engine   TEXT    NOT NULL,
    language     TEXT    NOT NULL,
    created_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    workspace    TEXT    NOT NULL DEFAULT 'shared'
);
INSERT INTO meetings_new (id, title, source, source_name, started_at, duration_s, stt_engine,
                          language, created_at, workspace)
SELECT id, title, source, source_name, started_at, duration_s, stt_engine,
       language, created_at, workspace FROM meetings;
DROP TABLE meetings;
ALTER TABLE meetings_new RENAME TO meetings;
CREATE INDEX idx_meetings_workspace ON meetings (workspace, created_at);

CREATE TABLE documents_new (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace   TEXT    NOT NULL DEFAULT 'shared',
    name        TEXT    NOT NULL,
    kind        TEXT    NOT NULL CHECK (kind IN ('md', 'txt', 'pdf')),
    sha256      TEXT    NOT NULL,
    size_bytes  INTEGER NOT NULL CHECK (size_bytes >= 0),
    pages       INTEGER,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (workspace, sha256)
);
INSERT INTO documents_new (id, workspace, name, kind, sha256, size_bytes, pages, created_at)
SELECT id, workspace, name, kind, sha256, size_bytes, pages, created_at FROM documents;
DROP TABLE documents;
ALTER TABLE documents_new RENAME TO documents;
CREATE INDEX idx_documents_workspace ON documents (workspace, created_at);

CREATE TABLE chunks_new (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id   INTEGER REFERENCES meetings (id) ON DELETE CASCADE,
    document_id  INTEGER REFERENCES documents (id) ON DELETE CASCADE,
    ordinal      INTEGER NOT NULL CHECK (ordinal >= 0),
    text         TEXT    NOT NULL,           -- shown to the user and quoted in answers
    search_text  TEXT    NOT NULL,           -- context line + plain text: input of FTS and embeddings
    t_start      REAL,                       -- meetings: seconds from the start
    t_end        REAL,
    page         INTEGER,                    -- PDF: 1-based page number
    section      TEXT,                       -- Markdown: heading path, "Деплой › Откат"
    workspace    TEXT    NOT NULL DEFAULT 'shared',
    CHECK ((meeting_id IS NULL) <> (document_id IS NULL)),
    CHECK (t_end IS NULL OR t_start IS NULL OR t_end >= t_start)
);
INSERT INTO chunks_new (id, meeting_id, document_id, ordinal, text, search_text, t_start, t_end,
                        page, section, workspace)
SELECT id, meeting_id, document_id, ordinal, text, search_text, t_start, t_end,
       page, section, workspace FROM chunks;
DROP TABLE chunks;
ALTER TABLE chunks_new RENAME TO chunks;
CREATE UNIQUE INDEX idx_chunks_meeting_ordinal ON chunks (meeting_id, ordinal)
    WHERE meeting_id IS NOT NULL;
CREATE UNIQUE INDEX idx_chunks_document_ordinal ON chunks (document_id, ordinal)
    WHERE document_id IS NOT NULL;
CREATE INDEX idx_chunks_workspace ON chunks (workspace);

-- The same triggers as in 0002 (DROP TABLE removed them with the old table).
CREATE TRIGGER chunks_after_delete AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.id;
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'index_version';
END;

CREATE TRIGGER chunks_after_insert AFTER INSERT ON chunks BEGIN
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'index_version';
END;

CREATE TABLE llm_reservations_new (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    amount_usd  REAL    NOT NULL CHECK (amount_usd >= 0)
);
INSERT INTO llm_reservations_new (id, created_at, amount_usd)
SELECT id, created_at, amount_usd FROM llm_reservations;
DROP TABLE llm_reservations;
ALTER TABLE llm_reservations_new RENAME TO llm_reservations;

-- Every search snapshot taken before the rebuild is reloaded.
UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'index_version';
