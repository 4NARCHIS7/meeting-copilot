# Changelog

Notable changes per version. The format follows [Keep a Changelog](https://keepachangelog.com/);
versions are in `pyproject.toml`. Pull request numbers link to GitHub.

## 0.6.0 - 2026-12-29

### Added
- The people on the other side of a call are told apart by voice: «Собеседник 1»,
  «Собеседник 2»… in the live transcript, the archive, the summary, the answers and the
  export, and «Спикер 1», «Спикер 2» in uploaded recordings. It runs on this machine with a
  29 MB model, downloaded once; `MC_SPEAKERS=false` turns it off (ADR 0013) (#6, #44).
- A phrase in which another person takes over without a pause is cut there: each of them gets
  a line and a label of their own, in a call and in uploaded recordings. It takes a second
  model, 6 MB, downloaded once (ADR 0014) (#45).
- A meeting's page lists its participants with their share of the talk, and gives them names,
  which the transcript, the search, the summary and the unedited issue drafts then use
  (`POST /api/meetings/{id}/speakers`). One name for two voices joins them (#44).
- `mc bench-speakers` measures it on a recording with a known record of who spoke when (#44).

## 0.5.0 - 2026-12-22

### Added
- Thin-proxy local read-only MCP server (`mc mcp`) over stdio JSON-RPC 2.0 for Claude Code,
  Claude Desktop, and Cursor (`meetings_list`, `meeting_get`, `meetings_search`, `kb_search`,
  `action_items_list`, `live_context_get`), proxying to `mc serve` (`X-MC-Client: mcp`) when
  running and falling back to read-only SQLite + FTS5 (`< 60 MB` RSS, `< 100 ms` latency),
  plus `GET /api/live/{session_id}/context` (ADR 0010) (#34).
- Retrieval debugger (`POST /api/search` over `search_detailed()` with `kind` filter and
  `identifier_match`) and «Проверка поиска» page in the Web UI (#34).
- Deterministic linear-time secret redaction (`kb/redact.py`: PEM keys, `Bearer`, `sk-*`,
  `ghp_*`/`github_pat_*`, `AKIA*` -> `[REDACTED]`) applied pre-chunking, pre-embedding,
  on reindex, on live context windows, and on all MCP outputs (ADR 0011) (#34).
- SQLite migration `0011` (`glossary_terms`, `action_item_issues`): editable IT glossary
  (`/api/glossary`, `mc glossary`, Web UI editor with live hot-reload into active calls)
  (ADR 0011) (#34).
- Obsidian Markdown export (`GET /api/meetings/{id}/export?format=md`, «Скачать .md» /
  «Копировать Markdown» in `web/archive.mjs`) (#34).
- In-session Q&A history, «Копировать» button, and configurable 1-click Quick Actions in
  `web/ask.mjs`, including manually triggered «Сверить с прошлыми решениями» (#34).
- Post-call HITL GitHub Issues agent (`agents/github_issues.py`, `/api/issues*`, `mc issues`,
  `web/issues.mjs`): quote-verified non-clobbering drafts, preview/edit, explicit confirmation
  gate, SQLite idempotency (`task_key`), and two-step rollback; completely disabled in
  `MC_MODE=demo` (ADR 0010) (#34).
- «Спросить об этой встрече» on a meeting's page (`meeting_id` in `POST /api/ask`): the answer
  comes from that meeting only, names its sources by time, and a click goes to the reply
  (ADR 0003) (#40).
- Biome lints and formats the web UI, `node --test` unit-tests its pure functions (the SSE
  parser, time formatting, segment merging, source links, routes, Quick Actions, issue
  helpers); CI runs both (#33).
- Tests for whole CLI commands and for the extract worker's side of the socket (#33).
- The Mac app has a window and a Dock icon (ADR 0008): the call's controls in a bar on top and
  the web UI under it, in the theme picked there, with menus, ⌘1 to ⌘4 for the sections, file
  upload and downloads. It moves to «Звонок» when a call begins, starts the server again if it
  stopped, and closing it leaves the menu bar item and the call alone (#41).

### Changed
- A new web UI (ADR 0012): a side panel with the sections and the meetings by date, «Вопрос» as
  the start page with a conversation instead of a box on the knowledge base page, a tape of who
  spoke when on the call, in a meeting (click it to move there) and in every row of the archive,
  a filter for the archive, light and dark themes, the Onest font from the app itself, and
  pages that fit a phone. Old links keep working (#37).
- `GET /api/meetings?cards=1` also returns each meeting's `headline` and `voices`; without
  `cards` nothing changes (#37).
- `Glossary.apply()` no longer uses `snowballstemmer`; it matches explicit word-boundary
  variants and applies safe case-suffix rules only for single-word terms `>= 6` characters,
  preventing false positives on short Russian words such as «под» vs `Pod` (ADR 0011) (#34).
- `cli/__init__.py` lazy-imports heavy modules and fast-paths `mc mcp` to keep RSS under 60 MB
  (#34).
- Search after a write reads only what changed: new chunks are appended to the in-memory
  index, deleted ones dropped, and a full reload happens only when vectors are rewritten
  (migration 0010). 8,000 chunks: 37 ms for a full load, 4 ms after a new document (#33).
- Connected folders: why a file or a folder failed is stored as a code next to the English
  text (migration 0009), and the web UI shows it in Russian (#33).
- The e5 search model embeds with 4 threads again: connected folders wait for the end of a
  call, so indexing rarely shares the CPU with one (#33).
- Limits that several modules share (title and question length, the sample rate, sizes) are
  in one module, and the web UI's input limits are checked against the server's (#33).
- A folder pass reports how many files of other kinds it did not read (#33).
- API handlers hold no SQL; the queries moved to `db.py`, `kb/store.py`, `transcripts.py`,
  `demo/sandbox.py` and `folders/` (#33).
- Times a person sees (a call's default title, report stamps) are explicitly local; reports
  carry the UTC offset (#33).

### Fixed
- Cancelling an answer no longer asks the same question again: «Отменить» turned into the submit
  button before its click was over, and the second answer was paid for (#40).
- In the panel next to a transcript, a streaming answer stays in view as it grows (#40).
- After an update the browser no longer shows the old web UI, or old modules next to new ones,
  for hours: it asks about every file of the page each time (#38).
- Web UI in Safari and in the Mac app's window: lists look like the other fields, a file name
  under a meeting's title moves to the next line whole, and «Вопрос» opens with the cursor in
  its field (#39).
- `deploy/Caddyfile` is formatted as `caddy fmt` writes it, so Caddy no longer warns at start (#33).
- A summary cut off at the model's length limit no longer passes for a complete one: the limit
  is 4,000 tokens instead of 1,200, the page and the Markdown export say when items may be
  missing, and a cut answer never replaces a complete summary, during a call or after it (#36).
- Web UI: when the model or GitHub fails, the page shows the server's reason instead of «Нет
  связи с сервером», and an issue card shows its new status without a reload (#36).
- `mc mcp` answers from SQLite when `mc serve` stops mid-request, and one bad request gets an
  error instead of ending the process (#36).
- A call from the Mac agent is dated by when it began, on the Mac's clock: an evening call west
  of Greenwich used to get tomorrow's date in the export, the citations and the issue drafts.
  Files and transcripts without a date get the local one too (#42).
- A call is saved and searchable before its final summary is written, not after: the summary may
  wait minutes for the model, and a crash meanwhile lost the whole call (#42).
- A summary made in one go reads up to 240,000 characters of a meeting instead of its last
  60,000 (about an hour); local models and the demo keep the old limit. When the start still does
  not fit, the page and the export say from what moment the summary was made, and it never
  replaces one of the whole meeting (#42).
- GitHub issue drafts: a new summary no longer adds a second draft for a task it words
  differently, drafts nobody edited follow it, and quotes are still found after
  «Переиндексировать» rewrote terms; tasks left without a draft are counted (migration `0012`,
  ADR 0010) (#42).
- `mc glossary` reaches a running `mc serve`, also in the middle of a call (ADR 0011) (#42).
- A question asked after `MC_EMBEDDING_MODEL` was changed says to run `mc reindex --all` instead
  of «Внутренняя ошибка сервера» (#42).

## 0.4.0 - 2026-12-17

### Added
- The «Звонок» tab opens or reloads a long call with one `snapshot` event instead of every
  event since the start (`GET /api/live/{id}/events?snapshot=1`, docs/live-protocol.md) (#31).
- A quick start in the README, this changelog and CONTRIBUTING; GitHub actions and the uv
  image pinned by digest (#24).
- Web UI: «Нет связи с сервером» with a retry and an automatic look for the server, a
  cancel button for an answer, a question to the knowledge base without a call (#25).
- Mac agent in the menu bar: a call starts and ends with one button (#20, ADR 0008).
- GigaAM-v4 as a candidate speech-to-text engine for `mc bench` (#21, ADR 0009).
- Prices for every Claude model; Claude Haiku 5.5 is the default model (#14).
- CI runs mypy, a wider ruff rule set and a coverage gate at 88% (#16).

### Changed
- Long calls: a rolling summary refresh sends only what was said since the previous one
  (plus three utterances before it) with the previous summary, after 250 new words and
  60 s (was 120 words and 20 s, with the whole transcript each time); quotes are still
  checked against the whole call. An hour of speech: ~39 refreshes and ~53k input tokens
  instead of ~79 and ~1M (estimated). Demo replays keep a summary every 120 words (#31).
- Claude: the system prompt carries a prompt-cache breakpoint (#31).
- A call recorded by the Mac agent has the CPU to itself: connected folders are not synced
  during it (what changed is synced right after), GigaAM loads only its speech model for a
  live call (its PyTorch speech detector loads when a recording needs timestamps or is
  longer than 29 s), PyTorch uses at most 4 threads and the e5 search model 2 (#32).
- Indexing: e5 embeds more than one batch shortest text first, 24% faster on the project's
  docs (AUDIT P6). Long calls: the word count for the rolling summary is kept as phrases
  come, and an echo is looked for among the last 30 s of phrases only (AUDIT P7, #32).
- Menu bar app: `make-app.sh` signs with `CODESIGN_IDENTITY` when it is set, so the
  permissions survive a rebuild; an environment set up with `uv sync` is started as it is
  (`uv run --no-sync`) (#32).
- GigaAM-v4 is the default speech-to-text engine: it beat Whisper on the author's takes and,
  live, on a public eight-speaker standup (ADR 0009). Install it with
  `uv sync --extra gigaam`; `MC_STT_ENGINE=whisper-mlx` brings Whisper back. `mc bench`
  compares `gigaam,whisper-mlx` by default.
- Live latency tail: past 10 s a phrase ends at its first short pause, a monologue with no
  breath is cut at a gap between words, and a live phrase is decoded once within a token
  budget; the slowest phrase 4.0 s -> 1.7 s on an M1 Pro, word error rate unchanged or lower
  (#26, ADR 0006). The call's stats report how long finals waited for the speech engine.
- Polling stops while a browser tab is hidden (#25).
- Live latency: the final text of a phrase is transcribed during the pause that ends it,
  median 1.64 s -> 1.07 s on an M1 Pro at the same word error rate (#19, ADR 0006).
- The live event stream holds no server thread while a call screen is open (#19).
- `mc live-feed` and the agent's "saved" message report how far the audio intake fell
  behind real time, the speech engine's passes and busy time, and the steps after the stop;
  the latency numbers of #19 are measured with them (#23).
- One language rule: the web UI and the Mac agent speak Russian; code, logs, the `mc` CLI
  and the documentation are English. The "Live" tab is now «Звонок» (#18).
- `api.py` and `cli.py` are packages split by area; the extract/kb import cycle is gone (#15).
- Fair demo quotas: a refused request costs nothing, the demo will not start with an unknown
  model price (#14).

### Security
- Public demo: the per-address limits count an IPv6 client's whole /64 as one client,
  `/api/usage` is gone from the demo (404), Caddy drops connections that are slow to send
  their headers or sit idle, and HSTS covers subdomains (AUDIT S2, S3, S5; #30).

### Fixed
- Menu bar app in a clone with no environment yet: the server it set up had no GigaAM,
  the default speech engine, and no OCR (`uv run --extra gigaam --extra ocr` now) (#32).
- A call's text is kept when saving it fails (written to `data/unsaved/`), leftover audio is
  removed (#13).
- Readable errors instead of a traceback when MLX or a model's weights are missing (#17).
- The audit's safe fixes: see [AUDIT.md](AUDIT.md) (#12).

## 0.3.1 - 2026-12-12

### Fixed
- Mac agent: keeps the microphone when the input device switches mid-call, warns when the
  microphone is silent (#11).
- Demo deployment: updates pull fresh base images (#10).

## 0.3.0 - 2026-12-12

### Added
- Connected folders: Word, PowerPoint, Excel and scans, parsed in an isolated worker and kept
  in step incrementally by a watcher; scans are read by the Mac's Vision OCR (#9, ADR 0007).
- Folder indexing benchmark; Office files and scans in the search evaluation corpus.

## 0.2.0 - 2026-12-05

### Added
- Knowledge base with hybrid search: SQLite FTS5 and e5-small vectors fused with RRF
  (ADR 0002).
- Grounded answers with verified citations (ADR 0003); Claude, OpenRouter and other
  providers.
- Web UI with summaries, action items and Live replay (ADR 0004).
- Public demo mode: sandboxes, a hard daily budget, Docker and Caddy (ADR 0005).
- Live capture of a call on the Mac: `mc-agent` on ScreenCaptureKit, Silero VAD, live
  Whisper with drafts and echo suppression, the agent's WebSocket (ADR 0006).
- `mc live-feed`: plays a recording into the server as a live call.
- CI: lint, tests, the demo image and the Mac agent.

### Fixed
- Findings of the first security and robustness review (F01-F11): sandbox isolation, bounded
  chunking and citations, streams closed when the client goes away, demo upload limits.

## 0.1.0 - 2026-12-01

### Added
- Project skeleton, SQLite storage, speech-to-text with Whisper large-v3-turbo (MLX) and the
  STT benchmark that chose it (ADR 0001).
