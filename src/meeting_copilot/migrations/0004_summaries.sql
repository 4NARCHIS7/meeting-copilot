-- Stage 4: meeting summaries (summary points, decisions, action items), and "summary" as a
-- purpose in the usage ledger.

CREATE TABLE meeting_summaries (
    meeting_id  INTEGER PRIMARY KEY REFERENCES meetings (id) ON DELETE CASCADE,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    provider    TEXT    NOT NULL,
    model       TEXT    NOT NULL,
    content     TEXT    NOT NULL CHECK (json_valid(content))
);

-- SQLite cannot change a CHECK constraint in place: rebuild llm_usage with the new purpose.
CREATE TABLE llm_usage_new (
    id                  INTEGER PRIMARY KEY,
    created_at          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    purpose             TEXT    NOT NULL CHECK (purpose IN ('answer', 'eval', 'summary')),
    provider            TEXT    NOT NULL,
    model               TEXT    NOT NULL,
    input_tokens        INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    cache_read_tokens   INTEGER NOT NULL DEFAULT 0 CHECK (cache_read_tokens >= 0),
    cache_write_tokens  INTEGER NOT NULL DEFAULT 0 CHECK (cache_write_tokens >= 0),
    tokens_estimated    INTEGER NOT NULL DEFAULT 0 CHECK (tokens_estimated IN (0, 1)),
    cost_usd            REAL    CHECK (cost_usd IS NULL OR cost_usd >= 0),
    latency_ms          REAL,
    ttft_ms             REAL,
    outcome             TEXT    NOT NULL CHECK (outcome IN ('answered', 'refused', 'error'))
);

INSERT INTO llm_usage_new (id, created_at, purpose, provider, model, input_tokens,
    output_tokens, cache_read_tokens, cache_write_tokens, tokens_estimated, cost_usd,
    latency_ms, ttft_ms, outcome)
SELECT id, created_at, purpose, provider, model, input_tokens, output_tokens,
    cache_read_tokens, cache_write_tokens, tokens_estimated, cost_usd, latency_ms, ttft_ms,
    outcome
FROM llm_usage;

DROP TABLE llm_usage;
ALTER TABLE llm_usage_new RENAME TO llm_usage;
CREATE INDEX idx_llm_usage_created ON llm_usage (created_at);
