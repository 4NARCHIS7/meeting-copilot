-- Stage 2: knowledge base. Uploaded documents, searchable chunks of meetings and documents,
-- a full-text index over word stems and one embedding vector per chunk.

CREATE TABLE documents (
    id          INTEGER PRIMARY KEY,
    name        TEXT    NOT NULL,            -- file name only, never an absolute path
    kind        TEXT    NOT NULL CHECK (kind IN ('md', 'txt', 'pdf')),
    sha256      TEXT    NOT NULL UNIQUE,     -- the same file is stored once
    size_bytes  INTEGER NOT NULL CHECK (size_bytes >= 0),
    pages       INTEGER,                     -- PDF only
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- A chunk is the unit of search and of citation. It belongs to exactly one meeting or one
-- document; (owner, ordinal) is unique, so re-indexing cannot leave duplicates behind.
CREATE TABLE chunks (
    id           INTEGER PRIMARY KEY,
    meeting_id   INTEGER REFERENCES meetings (id) ON DELETE CASCADE,
    document_id  INTEGER REFERENCES documents (id) ON DELETE CASCADE,
    ordinal      INTEGER NOT NULL CHECK (ordinal >= 0),
    text         TEXT    NOT NULL,           -- shown to the user and quoted in answers
    search_text  TEXT    NOT NULL,           -- context line + plain text: input of FTS and embeddings
    t_start      REAL,                       -- meetings: seconds from the start
    t_end        REAL,
    page         INTEGER,                    -- PDF: 1-based page number
    section      TEXT,                       -- Markdown: heading path, "Деплой › Откат"
    CHECK ((meeting_id IS NULL) <> (document_id IS NULL)),
    CHECK (t_end IS NULL OR t_start IS NULL OR t_end >= t_start)
);

CREATE UNIQUE INDEX idx_chunks_meeting_ordinal ON chunks (meeting_id, ordinal)
    WHERE meeting_id IS NOT NULL;
CREATE UNIQUE INDEX idx_chunks_document_ordinal ON chunks (document_id, ordinal)
    WHERE document_id IS NOT NULL;

-- Full-text index. The column holds pre-computed Snowball stems ("встречи" -> "встреч"),
-- because FTS5 has no Russian stemmer. rowid = chunks.id.
CREATE VIRTUAL TABLE chunks_fts USING fts5 (stems, tokenize = 'unicode61 remove_diacritics 0');

-- One float32 vector per chunk; which model produced them is recorded in kb_meta.
CREATE TABLE chunk_vectors (
    chunk_id  INTEGER PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    vector    BLOB    NOT NULL
);

CREATE TABLE kb_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);

-- Bumped on every chunk change; search keeps vectors in memory and reloads them when it moves.
INSERT INTO kb_meta (key, value) VALUES ('index_version', '0');

-- FTS5 tables do not take part in foreign keys: keep them in step with triggers. These also
-- fire for chunks deleted by ON DELETE CASCADE when a meeting or document is removed.
CREATE TRIGGER chunks_after_delete AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.id;
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'index_version';
END;

CREATE TRIGGER chunks_after_insert AFTER INSERT ON chunks BEGIN
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'index_version';
END;

-- Re-embedding with another model rewrites vectors in place.
CREATE TRIGGER chunk_vectors_after_update AFTER UPDATE ON chunk_vectors BEGIN
    UPDATE kb_meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'index_version';
END;
