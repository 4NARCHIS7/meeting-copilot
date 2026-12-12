-- Connected folders (ADR 0007): folders on this computer that the knowledge base keeps in
-- step with, Word / PowerPoint / Excel documents, and text recognised in scans and pictures.
--
-- Documents are content-addressed: one row per distinct content (SHA-256) per workspace,
-- however many paths hold it. A file renamed or copied inside a connected folder points at
-- the document it already has, so it is never parsed or embedded again; the document goes
-- away when its last path does (and it was not uploaded by hand as well).

-- New document kinds, and whether a person uploaded the document (then it stays until they
-- delete it) or only connected folders hold it (then the last path removed deletes it).
-- SQLite cannot change a CHECK constraint in place: rebuild the table with its rows and ids
-- (the migration runner switches foreign keys off, chunks keep pointing at the same ids).
CREATE TABLE documents_new (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace   TEXT    NOT NULL DEFAULT 'shared',
    name        TEXT    NOT NULL,
    kind        TEXT    NOT NULL
                CHECK (kind IN ('md', 'txt', 'pdf', 'docx', 'pptx', 'xlsx', 'image')),
    sha256      TEXT    NOT NULL,
    size_bytes  INTEGER NOT NULL CHECK (size_bytes >= 0),
    pages       INTEGER,                     -- PDF pages, slides, or sheets
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    uploaded    INTEGER NOT NULL DEFAULT 1 CHECK (uploaded IN (0, 1)),
    UNIQUE (workspace, sha256)
);
INSERT INTO documents_new (id, workspace, name, kind, sha256, size_bytes, pages, created_at,
                           uploaded)
SELECT id, workspace, name, kind, sha256, size_bytes, pages, created_at, 1 FROM documents;
DROP TABLE documents;
ALTER TABLE documents_new RENAME TO documents;
CREATE INDEX idx_documents_workspace ON documents (workspace, created_at);

-- A folder is connected from the command line only (`mc folders add`), never from the web
-- UI, and never in demo mode. `path` is absolute and resolved (no symbolic links in it).
CREATE TABLE folders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT    NOT NULL UNIQUE,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    synced_at   TEXT,                        -- end of the last complete sync
    sync_ms     INTEGER,                     -- how long it took
    error       TEXT                         -- why the last sync could not run, if it could not
);

-- What the last sync saw of each file it considered. size + mtime decide whether a file
-- has to be read again; the hash decides whether its content is new.
--   indexed  its text is searchable (document_id is set)
--   ocr      waiting for text recognition (scans, pictures); typed pages may be searchable
--   skipped  not read on purpose: too large, nothing to read, no text recogniser
--   failed   could not be read (damaged, encrypted, too slow); not retried until it changes
CREATE TABLE folder_files (
    folder_id    INTEGER NOT NULL REFERENCES folders (id) ON DELETE CASCADE,
    rel_path     TEXT    NOT NULL,           -- '/'-separated, relative to the folder
    kind         TEXT    NOT NULL,
    size_bytes   INTEGER NOT NULL CHECK (size_bytes >= 0),
    mtime_ns     INTEGER NOT NULL,
    sha256       TEXT,
    document_id  INTEGER REFERENCES documents (id) ON DELETE SET NULL,
    status       TEXT    NOT NULL CHECK (status IN ('indexed', 'ocr', 'skipped', 'failed')),
    reason       TEXT,
    ocr_pending  INTEGER NOT NULL DEFAULT 0 CHECK (ocr_pending >= 0),
    updated_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (folder_id, rel_path)
);
CREATE INDEX idx_folder_files_document ON folder_files (document_id);
CREATE INDEX idx_folder_files_sha256 ON folder_files (sha256);

-- A document only folders held goes away with its last path. Triggers also fire for rows
-- removed by ON DELETE CASCADE (a folder disconnected), so nothing is left behind.
CREATE TRIGGER folder_files_release_on_delete AFTER DELETE ON folder_files
WHEN old.document_id IS NOT NULL BEGIN
    DELETE FROM documents
     WHERE id = old.document_id AND uploaded = 0
       AND NOT EXISTS (SELECT 1 FROM folder_files WHERE document_id = old.document_id);
END;

CREATE TRIGGER folder_files_release_on_update AFTER UPDATE OF document_id ON folder_files
WHEN old.document_id IS NOT NULL AND old.document_id IS NOT new.document_id BEGIN
    DELETE FROM documents
     WHERE id = old.document_id AND uploaded = 0
       AND NOT EXISTS (SELECT 1 FROM folder_files WHERE document_id = old.document_id);
END;

-- Recognised text, by the content's full SHA-256 (not by path, not by a sample of the
-- bytes): a moved or renamed scan is not read again, and a long scan that was interrupted
-- continues at the page where it stopped. `engine` names the recogniser and its languages.
CREATE TABLE ocr_cache (
    sha256      TEXT    NOT NULL,
    page        INTEGER NOT NULL CHECK (page >= 1),
    engine      TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (sha256, page, engine)
);
