# 0011. Editable IT Glossary Without Snowball Stemming and Pre-Storage Secret Redaction

- Status: accepted
- Date: 2026-12-19

## Context

Three quality and safety gaps surfaced as `v0.5.0` expanded retrieval, MCP access, and Russian IT
transcription workflows:

1. **False positives in glossary normalization (`Glossary.apply()`).** Relying on Snowball stems
   or aggressive prefix rules for short Russian words corrupts ordinary Russian speech — for
   example, mapping the preposition «под» (or verbs like «подождать» and nouns like «подключение»)
   to `Pod`, or «жир» to `Jira`. At the same time, users needed to edit terms in the Web UI and see
   changes take effect on the next phrase of a live call without restarting `mc serve`.
2. **Untranslated folder failure strings (`AUDIT.md` Q9).** `folder_files.reason` stored English
   diagnostic sentences directly in SQLite and rendered them in the Russian Web UI.
3. **Credentials in transcripts and documents.** Developers often paste API keys (`sk-*`,
   `ghp_*`, `AKIA*`, `Bearer ...`) or PEM private keys into notes or mention/paste them in tools.
   Once indexed into SQLite chunks or live context, those secrets could reach cloud LLMs or MCP
   clients.

## Decision

### 1. Database-backed IT glossary without `snowballstemmer`

**Schema and hot-reload.** Migration `0011` introduces `glossary_terms (id, canonical, variants,
created_at, updated_at)`. On first access (`ensure_seeded` / `load_effective_glossary`), an
unseeded database imports `MC_GLOSSARY_PATH` if configured; subsequent CRUD via `/api/glossary` or
`mc glossary` updates SQLite. `LiveCapture` resolves a callable glossary provider per recognized
phrase, and the server reads the terms again each time (`GlossaryCache` rebuilds the matcher only
when they changed), so edits take effect immediately during an active call, also those another
process made with `mc glossary` (changed 2026-12-22: the cache used to be dropped only by the API,
and the command line reached a running server after a restart).

**Exact variants + safe prefix matching for long words only (`>= 6` characters).** `glossary.py`
never imports `snowballstemmer`:
- Every explicit variant compiles to a word-boundary pattern `(?<!\w)...(?!\w)` (case-insensitive,
  allowing whitespace/hyphen variation across multi-word variants).
- Only single-word alphanumeric variants of length `>= 6` (without spaces or hyphens) receive
  controlled Russian/English case-suffix matching (`_CASE_SUFFIXES`, plus trailing-vowel stripping
  when `len >= 7`).
- Short words (`< 6` chars, e.g., «под», «докер», «хелм») get exact word-boundary matches only.
- All rules are sorted by `(is_exact, key_length)` descending and compiled into a single-pass
  alternation regex with a match-callback lookup, preventing earlier canonical replacements from
  being re-matched by later rules.

### 2. Why a connected folder's file was not read (`AUDIT.md` Q9)

Planned here as single `reason_code` / `error_code` columns; merged instead as PR #33's notes,
which carry numbers ("2 hidden slides", "attempt 2 of 3"): migration `0009` stores them as JSON
codes next to the English `reason` (`notes.py`), and the server words them in Russian for the web
UI (`ui_text.NOTE_TEXTS`). See ADR 0007.

### 3. Deterministic linear-time secret redaction (`kb/redact.py`)

`src/meeting_copilot/kb/redact.py` provides pure-stdlib `redact_secrets()`, `redact_value()`, and
`redact_chunks()` (zero `numpy`/`av`/`torch`/`kb.chunking` imports so lightweight tools like
`mc mcp` can share it). Five linear-time patterns scrub secrets to `[REDACTED]`:
1. Multiline PEM private keys (`-----BEGIN ... PRIVATE KEY-----...-----END ... PRIVATE KEY-----`),
2. `Bearer` tokens (case-insensitive; a token has a digit and 16+ characters, or 40+, so
   "Bearer authentication" in a sentence stays as it is),
3. OpenAI / Anthropic `sk-*` keys,
4. GitHub tokens (`ghp_*`, `gho_*`, `ghu_*`, `ghs_*`, `ghr_*`, `github_pat_*`),
5. AWS Access Key IDs (`AKIA*`).

Documents are scrubbed **before** chunk splitting (`kb/store.py`, `kb/reader.py`): their chunks
are all that is kept of them. A meeting's segments are different: they are the record of what was
said, so they are stored as recognised or imported, and what is made of them is scrubbed: chunks
before embedding (`_plan_meeting`), the transcript a summary sends to the model
(`rag/summary.transcript_text`), live context windows (`api/ask.py`, `api/live.py`), the
Markdown export, and recursively all MCP tool outputs (`mcp/server.py`). `_replace_chunks()` and
`reindex_all()` (which also rewrites `chunks_fts` rows) scrub again, and search hits are scrubbed
on the way out, which covers chunks written before 0.5.0 until `mc reindex` rewrites them.

## Alternatives

- **Use `snowballstemmer` in `Glossary.apply()`.** Rejected: Snowball is designed for search recall
  in FTS5, not high-precision text replacement; its aggressive stemming corrupts common short
  Russian words.
- **Redact secrets only on API/MCP output.** Rejected: storing unredacted chunks in SQLite and
  embedding raw secret tokens still leaves sensitive strings on disk and searchable; scrubbing
  pre-chunking also catches multiline PEM keys that would otherwise span chunk boundaries.
- **Translate folder reasons in SQLite at sync time.** Rejected: storing Russian sentences in
  SQLite mixes presentation language into storage (`AUDIT.md` Q9) and breaks English CLI output.

## Consequences

- `Glossary.apply()` eliminates Russian morphology false positives on short words while supporting
  live Web UI editing and hot-reload.
- Connected folder errors follow the project's boundary-translation rule (`AUDIT.md` Q9).
- Recognized secrets never enter SQLite chunks, FTS5, vector embeddings, RAG prompts, or MCP tool
  responses; re-indexing an older database via `mc reindex` scrubs legacy chunks in place. The
  segments of a meeting keep them: the archive shows the owner what was said, on their own Mac.
