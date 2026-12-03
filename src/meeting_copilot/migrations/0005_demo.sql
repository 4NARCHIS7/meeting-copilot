-- Stage 5: public demo. Workspaces (the shared archive and one sandbox per anonymous
-- visitor), an atomic daily budget, per-visitor quotas and the zero-cost demo cache.

-- 'shared' = the archive everybody sees (in local mode: all of your own data);
-- 32 hex characters = one visitor's sandbox, deleted after MC_DEMO_SANDBOX_TTL_HOURS.
ALTER TABLE meetings ADD COLUMN workspace TEXT NOT NULL DEFAULT 'shared';
CREATE INDEX idx_meetings_workspace ON meetings (workspace, created_at);

-- Documents: the same file may now live in several workspaces, so SHA-256 is unique per
-- workspace only. SQLite cannot drop a UNIQUE constraint in place: rebuild the table
-- (the migration runner switches foreign keys off for this, chunks keep their rows).
CREATE TABLE documents_new (
    id          INTEGER PRIMARY KEY,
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
SELECT id, 'shared', name, kind, sha256, size_bytes, pages, created_at FROM documents;

DROP TABLE documents;
ALTER TABLE documents_new RENAME TO documents;
CREATE INDEX idx_documents_workspace ON documents (workspace, created_at);

-- A copy of the owner's workspace on every chunk, so search can filter full-text and
-- vector candidates without joining two tables per row. Written together with the chunk.
ALTER TABLE chunks ADD COLUMN workspace TEXT NOT NULL DEFAULT 'shared';
CREATE INDEX idx_chunks_workspace ON chunks (workspace);

-- Money set aside for model calls in flight. A call reserves its worst-case cost before it
-- starts (in one BEGIN IMMEDIATE transaction with the budget check, so two parallel calls
-- cannot both squeeze under the cap) and swaps the reservation for the real cost after.
-- Rows older than a few minutes belong to a crashed process and no longer count.
CREATE TABLE llm_reservations (
    id          INTEGER PRIMARY KEY,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    amount_usd  REAL    NOT NULL CHECK (amount_usd >= 0)
);

-- Questions per visitor ('v:<id>') and per IP address ('ip:<address>') and UTC day.
CREATE TABLE demo_quota (
    key   TEXT    NOT NULL,
    day   TEXT    NOT NULL,
    used  INTEGER NOT NULL DEFAULT 0 CHECK (used >= 0),
    PRIMARY KEY (key, day)
);

-- Answers to the demo's example questions, computed once by `mc seed-demo` and then
-- served for free: the "sources" and "answer" events exactly as the pipeline produced them.
CREATE TABLE demo_answers (
    question_key  TEXT    PRIMARY KEY,         -- normalised question text
    question      TEXT    NOT NULL,
    position      INTEGER NOT NULL DEFAULT 0,  -- order of the example buttons
    payload       TEXT    NOT NULL CHECK (json_valid(payload)),
    created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- Rolling summaries for a replay of a shared meeting: the summary to publish once the
-- first `upto_segment` utterances have been played. Replays of the archive cost nothing.
CREATE TABLE replay_summaries (
    meeting_id    INTEGER NOT NULL REFERENCES meetings (id) ON DELETE CASCADE,
    upto_segment  INTEGER NOT NULL CHECK (upto_segment >= 1),
    content       TEXT    NOT NULL CHECK (json_valid(content)),
    PRIMARY KEY (meeting_id, upto_segment)
);
