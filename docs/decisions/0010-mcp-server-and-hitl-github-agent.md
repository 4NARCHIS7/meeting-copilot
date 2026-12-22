# 0010. Local Read-Only MCP Server and Post-Call HITL GitHub Issues Agent

- Status: accepted
- Date: 2026-12-19

## Context

By `v0.4.0`, Meeting Copilot stored transcripts, summaries, action items, and connected documents
in SQLite with hybrid FTS5 + `multilingual-e5-small` search. Two workflows remained external to
the tool:

1. **Developer AI clients (Claude Code, Claude Desktop, Cursor)** could not query past meetings,
   knowledge-base documents, action items, or an active call's rolling context directly without
   either duplicating a ~650 MB `e5-small` embedding model per MCP process or reading unredacted
   SQLite rows.
2. **Extracted action items** lived only inside meeting summaries; turning them into tracked tasks
   still meant copying text and quotes into an issue tracker by hand, with no safeguard against
   duplicate creation, unverified quotes, or leaked tokens.

Constraints:
- An MCP server launched by an editor must stay lightweight (`< 60 MB` RSS, `< 100 ms` latency)
  and strictly read-only, with zero writes or side effects in `MC_MODE=demo`.
- Issue creation is an irreversible external write, so it requires a human-in-the-loop (HITL)
  preview/edit/confirm workflow, strict idempotency, rollback, and GitHub Issues scope only (no
  Linear or Jira).

## Decision

### 1. Thin-proxy local read-only MCP server (`mc mcp`)

**Stdio JSON-RPC 2.0 over stdlib + `httpx`.** `meeting_copilot.mcp.server` implements `initialize`
(`2025-03-26` / `2024-11-05`), `notifications/initialized`, `ping`, `tools/list`, and
`tools/call` for six tools (`meetings_list`, `meeting_get`, `meetings_search`, `kb_search`,
`action_items_list`, `live_context_get`), all carrying read-only MCP annotations
(`readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`, `openWorldHint: false`).
`mc mcp` refuses to start when `MC_MODE=demo`.

**Proxy first, read-only SQLite + FTS5 fallback on transport loss.**
- When the local HTTP server (`127.0.0.1:8765`, IPv6-bracketed when needed) answers, `MCPServer`
  proxies calls with `X-MC-Client: mcp` and tight timeouts (`0.2 s` connect, `2.0 s` read). The
  API CSRF guard (`api/app.py`) admits `X-MC-Client: mcp` strictly on `POST /api/search`; all other
  mutating routes continue to require `X-MC-Client: web`.
- Live calls expose a non-streaming snapshot endpoint `GET /api/live/{session_id}/context` so
  `live_context_get` reads recent segments, summary, and redacted context without hanging on SSE.
- Only on `httpx.TransportError` (refused, timed out, or broken off mid-request) does `MCPServer`
  fall back to direct SQLite opened with `?mode=ro`, `PRAGMA query_only = ON`, and
  `PRAGMA busy_timeout = 1000`, using direct FTS5 SQL via `kb.text` and never calling
  `migrate()` or loading `e5-small`.
- Non-transport HTTP errors (`404`, `422`, `5xx`) are returned as structured MCP tool errors
  (`isError: true`) without falling back to SQLite.

**Import isolation and CLI fast-path.** `cli/__init__.py` lazy-imports heavy subcommands (`audio`,
`kb.store`, `kb.search`, `rag`, `stt`, `folders`, `serve`) and fast-paths `argv[0] == "mcp"`
before importing them, keeping `mc mcp` well below the 60 MB RSS and 100 ms latency targets. Every
outbound MCP payload passes through `kb.redact.redact_value()`.

### 2. Post-call HITL GitHub Issues agent (`mc issues` and `web/issues.mjs`)

**GitHub Issues only, disabled in `MC_MODE=demo`.** Configuration uses the strict `MC_*`
whitelist (`MC_GITHUB_TOKEN` as `SecretStr`, `MC_GITHUB_REPO`, `MC_GITHUB_API_URL`,
`MC_GITHUB_DEFAULT_LABELS`). Routes (`/api/meetings/*/issues*`, `/api/issues/*`,
`/api/action-items`) are omitted in `MC_MODE=demo`, `mc issues` exits with code `2`, and the UI
panel renders only on local editable meetings.

**Deterministic task keys, quote verification, and non-clobbering drafts.** Migration `0011` adds
`action_item_issues` keyed by a 32-char SHA-256 `task_key` over `(meeting_id, round(t_start, 3),
normalize(quote), normalize(text), occurrence)`. `generate_drafts()` re-verifies each quote
against meeting segments with `rag.summary._locate()`, scrubs secrets via `redact_secrets()`, and
never overwrites edited drafts or already-created issues.

**One draft per task, whatever the summary calls it** (changed 2026-12-22, migration `0012`). A
regenerated summary words the same task differently, so the key changes: before, the task got a
second draft and could become a second GitHub issue. A row now also stores the task's time, quote
and owner, and a task without its own key among the drafts takes the closest one (title
similarity decides) of the same person that has:
- a quote of the same utterance sharing half of its words, or
- a quote containing the other one, said within a minute, or
- nearly the same title (0.8 by `difflib`), wherever it was quoted from.

A matched draft nobody edited (`edited = 0`) follows the new wording, and one whose task the new
summary no longer has is deleted. Edited drafts and issues that were sent keep their text and take
the new key, so `GET /api/action-items` and MCP still know their status. `failed` and `creating`
rows keep the old key: it is in the marker of a request that may have reached GitHub.

**A glossary applied after the summary** rewrites `segments.text`, and a quote made before is no
longer in it. It is also looked for in `text_raw`, and then in the utterance the summary took it
from, where half of its words are enough: the quote was checked word for word when the summary
was made. Tasks whose quotes are not found get no draft, and the response, the page and
`mc issues draft` say how many (`skipped`).

**Explicit confirmation, atomic claim, and rollback.**
- `update_draft()` edits only rows in `draft` or `failed` state.
- `confirm_and_create()` requires `confirm=True` (CLI prompts `[y/N]` unless `--yes`; the web UI
  requires an explicit confirmation step). Inside `BEGIN IMMEDIATE` and a per-issue
  `threading.Lock`, `created` rows return `already_created=True` with zero GitHub calls,
  `creating`/`rolled_back` rows raise `409`, and eligible rows atomically transition to `creating`
  before `POST /repos/{owner}/{repo}/issues`. Tokens are never logged or persisted in errors.
- A request can reach GitHub and lose its answer (a timeout, the server stopping). Every body
  ends with a hidden `<!-- meeting-copilot task {task_key} -->` line, and a retry of a `failed`
  row, or of a `creating` row untouched for 2 minutes (`STALE_CLAIM_S`; the HTTP timeout is
  15 s), first lists the repository's issues updated since the draft was made and takes the one
  with its marker instead of creating a second. The issues list is read rather than the search
  API, which lags behind new issues. `MC_GITHUB_API_URL` must be https (http for localhost only).
- `rollback_issue()` requires `confirm=True`, posts `"Rolled back by Meeting Copilot."` (plus
  optional scrubbed reason) to `/issues/{number}/comments`, closes the issue with
  `state_reason: "not_planned"`, and transitions the local row to `rolled_back` only after both
  API calls succeed.

## Alternatives

- **Run `e5-small` inside `mc mcp`.** Rejected: each client session would allocate ~650 MB of
  ONNX Runtime + weights and add seconds of cold-start latency.
- **Allow `mc mcp` to read SQLite directly for all queries.** Rejected: when `mc serve` is running,
  proxying reuses the warm hybrid vector + FTS5 index (`VectorIndex`) and live session state.
- **Auto-create GitHub Issues right after a meeting ends.** Rejected: automatic external writes
  create noisy duplicates and risk pushing ASR mistakes or sensitive quotes without human review.
- **Support Linear/Jira alongside GitHub.** Rejected as out of scope and unnecessary complexity.

## Consequences

- Claude Code, Claude Desktop, and Cursor get fast, read-only, secret-scrubbed access to meetings,
  documents, action items, and live calls whether or not `mc serve` is running (hybrid search when
  running, FTS5 fallback when stopped).
- Action items move from meeting summaries into GitHub Issues with verified quotes/timecodes,
  human review, duplicate prevention, and reversible closure, while `MC_MODE=demo` remains
  completely isolated.
