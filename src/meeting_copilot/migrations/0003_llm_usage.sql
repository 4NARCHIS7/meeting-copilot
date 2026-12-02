-- Stage 3: one row per language-model call. Only metadata is stored: no question text,
-- no answer text, so the ledger can be kept and shared without leaking meeting content.

CREATE TABLE llm_usage (
    id                  INTEGER PRIMARY KEY,
    created_at          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    purpose             TEXT    NOT NULL CHECK (purpose IN ('answer', 'eval')),
    provider            TEXT    NOT NULL,
    model               TEXT    NOT NULL,
    input_tokens        INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    cache_read_tokens   INTEGER NOT NULL DEFAULT 0 CHECK (cache_read_tokens >= 0),
    cache_write_tokens  INTEGER NOT NULL DEFAULT 0 CHECK (cache_write_tokens >= 0),
    tokens_estimated    INTEGER NOT NULL DEFAULT 0 CHECK (tokens_estimated IN (0, 1)),
    cost_usd            REAL    CHECK (cost_usd IS NULL OR cost_usd >= 0),  -- NULL: price unknown
    latency_ms          REAL,
    ttft_ms             REAL,                                              -- time to first token
    outcome             TEXT    NOT NULL CHECK (outcome IN ('answered', 'refused', 'error'))
);

CREATE INDEX idx_llm_usage_created ON llm_usage (created_at);
