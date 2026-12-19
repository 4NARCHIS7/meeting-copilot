CREATE TABLE glossary_terms (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical   TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    variants    TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(variants)),
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

ALTER TABLE folder_files ADD COLUMN reason_code TEXT;
ALTER TABLE folders ADD COLUMN error_code TEXT;

CREATE TABLE action_item_issues (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id    INTEGER NOT NULL REFERENCES meetings (id) ON DELETE CASCADE,
    task_key      TEXT    NOT NULL UNIQUE,
    item_index    INTEGER NOT NULL CHECK (item_index >= 0),
    title         TEXT    NOT NULL,
    body          TEXT    NOT NULL,
    labels        TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(labels)),
    repo          TEXT    NOT NULL,
    status        TEXT    NOT NULL CHECK (status IN ('draft', 'creating', 'created', 'rolled_back', 'failed')),
    issue_number  INTEGER,
    issue_url     TEXT,
    error_message TEXT,
    created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_action_item_issues_meeting ON action_item_issues (meeting_id);
