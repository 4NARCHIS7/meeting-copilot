-- Stage 1: meetings and their transcript segments.
-- Times are seconds from the start of the meeting; timestamps are ISO-8601 UTC.

CREATE TABLE meetings (
    id           INTEGER PRIMARY KEY,
    title        TEXT    NOT NULL,
    source       TEXT    NOT NULL CHECK (source IN ('file', 'live')),
    source_name  TEXT,                       -- file name only, never an absolute path
    started_at   TEXT    NOT NULL,
    duration_s   REAL    CHECK (duration_s IS NULL OR duration_s >= 0),
    stt_engine   TEXT    NOT NULL,
    language     TEXT    NOT NULL,
    created_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE segments (
    id          INTEGER PRIMARY KEY,
    meeting_id  INTEGER NOT NULL REFERENCES meetings (id) ON DELETE CASCADE,
    -- Which audio track the words came from: 'me' = microphone, 'them' = system audio,
    -- 'mixed' = a mono file where both sides share one track.
    channel     TEXT    NOT NULL CHECK (channel IN ('me', 'them', 'mixed')),
    -- Who said it inside the channel. NULL in v1; filled by diarization later (v1.5).
    speaker     TEXT,
    t_start     REAL    NOT NULL CHECK (t_start >= 0),
    t_end       REAL    NOT NULL CHECK (t_end >= t_start),
    text        TEXT    NOT NULL,            -- after glossary normalisation
    text_raw    TEXT    NOT NULL,            -- exactly what the STT engine returned
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX idx_segments_meeting_time ON segments (meeting_id, t_start);
