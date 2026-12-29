# Meeting Copilot

[![CI](https://github.com/4NARCHIS7/meeting-copilot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/4NARCHIS7/meeting-copilot/actions/workflows/ci.yml)

A meeting assistant for work calls: captures your microphone and the call's system audio on
a Mac, shows a live transcript split into **Me / Them**, keeps a rolling summary and answers
questions over past meetings and uploaded documents, always citing the source and timestamp.

The web part (backend + database + UI) also runs as a public demo on an ordinary Linux server
without a GPU: **[217-30-10-236.sslip.io](https://217-30-10-236.sslip.io/)** (a fictional
archive; no sign-up).

> Status: **v0.6.0** — speech-to-text and the STT benchmark (1), knowledge base with
> hybrid search and retrieval debugger (2), grounded answers with verified citations and Q&A
> history/Quick Actions (3), web UI with Live replay, summaries, Obsidian `.md` export and action
> items (4), the public demo: sandboxes, hard budget, Docker + Caddy (5), live capture of a call
> on the Mac: ScreenCaptureKit menu-bar & desktop app, live transcription with speech detection,
> echo suppression, offline speaker diarization and turn cutting (6), connected folders with
> Office files, Vision OCR and reasons stored as codes, editable IT glossary with hot-reload,
> deterministic secret redaction, thin-proxy local read-only MCP server (`mc mcp`), and
> post-call HITL GitHub Issues agent.

**Try it in two minutes**, on any OS, with no models and no keys: deterministic stand-ins
replace speech-to-text, embeddings and the language model.

```bash
git clone https://github.com/4NARCHIS7/meeting-copilot && cd meeting-copilot
uv sync
printf 'MC_STT_ENGINE=fake\nMC_EMBEDDING_MODEL=fake\nMC_LLM_PROVIDER=fake\nMC_GLOSSARY_PATH=\n' > .env
uv run mc import-transcript bench/kb/meetings/*.md && uv run mc ingest bench/kb/docs
uv run mc serve              # http://127.0.0.1:8765: archive, search, answers, Live replay
```

With the real models (GigaAM-v4 speech-to-text, Claude or another provider) and the Mac
agent: [Quick start](#quick-start). Requires [uv](https://docs.astral.sh/uv/).

**Speech-to-text engine: GigaAM-v4 (Sber, MIT; PyTorch on the CPU).** Chosen by measurement
over Whisper large-v3-turbo (MLX), the v1 engine: 19.4% WER against 26.9% on the author's
hold-out take, and on a public eight-speaker standup played in live 9.6% against 12.8%, with
the text 0.7 s after a phrase ends instead of 1.0–1.2 s. Whisper stays one setting away
(`MC_STT_ENGINE=whisper-mlx`). Numbers, caveats and trade-offs:
[ADR 0009](docs/decisions/0009-stt-engine-gigaam.md) (and [ADR 0001](docs/decisions/0001-stt-engine.md)
for the v1 choice against NVIDIA Nemotron).

**Speakers: the other side's voices told apart, offline.** «Собеседник 1», «Собеседник 2»… while the
call goes on, names given afterwards, and a phrase is cut where another person takes over. On
sixteen meetings of the AMI corpus 5.4% of the speech time is credited to the wrong person (14.4%
with whole phrases); a call of two stays without numbers. Numbers, and where it fails:
[ADR 0013](docs/decisions/0013-speakers.md) and [ADR 0014](docs/decisions/0014-speaker-turns.md).

**Search: SQLite FTS5 over Snowball stems + multilingual-e5-small vectors, fused with RRF.**
On the evaluation corpus: hybrid recall@5 96%, recall@1 70%, p95 latency 8 ms (with Office
files and scans; 94% / 65% / 6 ms before them, and the old questions keep their ranks). Design and
known weak spots: [docs/decisions/0002-knowledge-base-search.md](docs/decisions/0002-knowledge-base-search.md).

**Connected folders: Word, PowerPoint, Excel and scans, kept in step by themselves.**
Point it at a folder; edits, renames and deletions reach search within seconds, and answers
cite the file and the slide, page, sheet rows or section. Office files are parsed by our own
parsers in a restricted worker process (zip-bomb, XML and pixel limits, no keys, no file
writes); scans are read by the Mac's built-in Vision OCR, nothing leaves the machine. Local
mode only. A folder of 1,000 files is indexed in 56 s and re-checked in 14 ms when nothing
changed; search recall@5 on the extended corpus 96%:
[docs/decisions/0007-connected-folders.md](docs/decisions/0007-connected-folders.md).

**Answers: every claim cites a verified quote, or the assistant refuses.** Works with Claude
(native citations, Haiku 5.5 by default), Gemini, OpenRouter, Ollama locally or any
OpenAI-compatible API; each provider has its own key in `.env`, switching is one setting.
Links are never passed through, planted instructions are flagged, every model call is costed
and capped by a daily budget: [docs/decisions/0003-grounded-answers.md](docs/decisions/0003-grounded-answers.md).

## Web UI

```bash
uv run mc serve          # then open http://127.0.0.1:8765
```

![A call in the web UI: the tape of who spoke when, the transcript, and the summary next to it](docs/media/ui-call.png)

*The pictures show the fictional demo archive, with a stand-in for the model.*

- **Вопрос** — the start page: ask the meetings and the documents. Every answer shows citation
  cards that open the meeting at the right second or the document. The conversation stays while
  you move between pages, answers are copied with their citations, and the Quick Actions under
  the field are yours to edit, including the manually triggered **«Сверить с прошлыми
  решениями»** (no background LLM polling).
- **Звонок** — a meeting as it happens (live): the tape of who spoke when, the transcript split
  into Me / Them, and next to it a rolling summary or questions that can cite the last minutes of
  the meeting. The source is a call recorded by the Mac agent (it opens here by itself) or a
  replay of a stored meeting ([docs/live-protocol.md](docs/live-protocol.md)).
- **Архив** — every meeting with its headline and tape, by date, and a filter. A meeting opens
  with its transcript, participants (click one to name them), summary, decisions and action
  items; each item links to its timestamp, and
  a click on the tape moves there. The field next to the transcript asks about that meeting only:
  the answer names its sources by time, and a click goes to the reply. Summaries are generated on demand, meetings export to
  Obsidian-ready Markdown («Скачать .md» / «Копировать Markdown» via
  `GET /api/meetings/{id}/export?format=md`), and local editable meetings include the HITL
  «Задачи в GitHub» review panel.
- **База знаний** — upload documents (.md / .txt / .pdf; locally also .docx / .pptx /
  .xlsx and scans) or meeting audio, connect folders (their state and why a file was not read, in
  Russian: stored as codes, translated on the server), edit the IT glossary («Глоссарий», local
  mode), and inspect retrieval scores in the «Проверка поиска» debugger (`POST /api/search`).

| Questions | Archive |
|---|---|
| ![A conversation: answers with the sources under them](docs/media/ui-ask.png) | ![The archive: headline, tape and date of each meeting](docs/media/ui-archive.png) |

Light and dark follow the system or the switch in the side panel, and every page fits a phone
([picture](docs/media/ui-phone.png)). Why it looks this way:
[docs/decisions/0012-web-ui-redesign.md](docs/decisions/0012-web-ui-redesign.md).

Preact + htm without a build step, strict CSP, no HTML from the server is ever rendered,
linted with [Biome](biome.json) and unit-tested with `node --test`
([tests/web](tests/web)):
[docs/decisions/0004-web-ui.md](docs/decisions/0004-web-ui.md).

Language: the web UI and the Mac agent speak Russian; code, logs, the `mc` command line and
these docs are in English. Exceptions keep English messages; `ui_text.py` words the ones
that reach a user in Russian, at the point where they leave the server.

## Live from the Mac

![A call on the Mac, live: the other side as Собеседник, the microphone as Я, saved to the archive at the end](docs/media/live-capture.gif)

*A call recorded on a MacBook, in real time (before the redesign of the web UI); the other side is a synthetic voice reading a
script. Each phrase shows up as a draft while it is spoken and settles once it ends;
Ctrl+C in the agent saves the call to the archive.*

```bash
agent/app/make-app.sh --install    # once: Command Line Tools are enough
open "/Applications/Meeting Copilot.app"
```

Meeting Copilot opens a window with the web UI and sits in the menu bar: **Начать звонок** in
either starts a call (and `uv run mc serve` in this clone if no server is running),
**Закончить звонок** saves it. The same call from a terminal:

```bash
uv run mc serve                                   # terminal 1
cd agent && swift build -c release && cd ..       # once
agent/.build/release/mc-agent --title "Планёрка"  # terminal 2; Ctrl+C ends the call
```

The agent records the call's audio (any app: Zoom, Meet, Telegram) as **Собеседник** (several
people there become **Собеседник 1**, **Собеседник 2**…) and
the microphone as **Я** through ScreenCaptureKit and streams them to the server. The server
finds speech with Silero VAD, transcribes each phrase with GigaAM-v4 (drafts while it is still
spoken), drops loudspeaker echoes and, at the end, saves the meeting to the archive as text:
no audio is kept. macOS asks once for Microphone and Screen & System Audio Recording, for
the app (or for your terminal with `mc-agent`): [agent/README.md](agent/README.md).

The audio endpoint exists only in local mode and only for this Mac's native agent (no web
page can open it); the public demo has none. Without a microphone, a recording can be
played into the same path as a live call:

```bash
uv run mc live-feed call.wav --split-stereo --speed 2 --reference call.txt   # WER, latency
```

Design, alternatives and measurements:
[docs/decisions/0006-mac-agent.md](docs/decisions/0006-mac-agent.md); the menu bar app:
[docs/decisions/0008-menu-bar-app.md](docs/decisions/0008-menu-bar-app.md).

## Connected folders

```bash
uv sync --extra ocr                      # Vision OCR for scans and pictures (macOS)
uv run mc folders add ~/Documents/Проект # connect and index; --no-ocr to skip scans
uv run mc folders list                   # folders, counts, last pass
uv run mc folders show 1                 # what was not read, and why
uv run mc folders sync                   # a pass now (mc serve keeps folders in step itself)
uv run mc folders remove 1               # disconnect: the index forgets, the files stay
```

- Read: .md, .txt, .pdf (text pages, and scanned pages by OCR), .docx, .pptx, .xlsx, and
  pictures (.png, .jpg, .heic, .tiff, .webp, .bmp, .gif) by OCR.
- Skipped: hidden files and folders, Office lock files, `node_modules`, `.git`, virtual
  environments, app bundles, symbolic links (never followed), other disks mounted inside.
  Hidden runs, slides and sheets inside documents are not indexed either.
- Not read, with the reason shown: old .doc/.ppt/.xls, password-protected files, files over
  `MC_FOLDERS_MAX_FILE_MB`, damaged files (stored as codes in SQLite, migration 0009, and
  translated to Russian on the server for the web UI).
- Settings: `MC_FOLDERS_*` in [.env.example](.env.example).

## MCP Server (`mc mcp`)

`uv run mc mcp` exposes a read-only stdio JSON-RPC 2.0 MCP server (local mode only; disabled
when `MC_MODE=demo`). When `mc serve` is running (`127.0.0.1:8765`), requests proxy to it
(`X-MC-Client: mcp`) to reuse the warm `e5-small` hybrid index and active call state without
loading a second ~650 MB embedding model; when the server is stopped, queries fall back to
read-only SQLite (`?mode=ro`, `PRAGMA query_only = ON`) + FTS5 (`< 60 MB` RSS, `< 100 ms`
latency). All returned fields are scrubbed for secrets.

Tools (all annotated `readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`,
`openWorldHint: false`):
- `meetings_list` — list meetings (`limit`, `offset`, `has_summary`)
- `meeting_get` — fetch meeting metadata, summary, and segments (`meeting_id`, `include_segments`, `max_segments`)
- `meetings_search` — search across meeting transcripts (`query`, `k`)
- `kb_search` — search across meetings and/or documents (`query`, `k`, `kind`)
- `action_items_list` — list extracted action items and linked issue status (`meeting_id`, `status`, `limit`)
- `live_context_get` — snapshot of recent segments, rolling summary, and context window of a live call (`session_id`, `max_segments`)

**Claude Code** (`.mcp.json` or CLI):

```bash
claude mcp add meeting-copilot -- uv --directory /path/to/meeting-copilot run mc mcp
```

**Claude Desktop** (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "meeting-copilot": {
      "command": "uv",
      "args": ["--directory", "/path/to/meeting-copilot", "run", "mc", "mcp"]
    }
  }
}
```

**Cursor** (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "meeting-copilot": {
      "command": "uv",
      "args": ["--directory", "/path/to/meeting-copilot", "run", "mc", "mcp"]
    }
  }
}
```

Design and trade-offs: [docs/decisions/0010-mcp-server-and-hitl-github-agent.md](docs/decisions/0010-mcp-server-and-hitl-github-agent.md).

## Retrieval Debugger, Secret Redaction & IT Glossary

- **Retrieval Debugger (`POST /api/search`)**: returns `best_vector_score`,
  `lexical_coverage`, `identifier_match`, and per-hit `fts_rank`, `vector_score`,
  `identifier_match`, and RRF `score` across `hybrid` / `fts` / `vector` modes and
  `all` / `meeting` / `document` scopes.
- **Deterministic Secret Redaction (`kb/redact.py`)**: linear-time patterns replace PEM
  private keys, `Bearer` tokens, `sk-*` keys, `ghp_*` / `github_pat_*` GitHub tokens, and
  `AKIA*` AWS keys with `[REDACTED]` before chunking and embedding, in what is sent to a
  model, in live context, export and MCP output. A meeting's own transcript keeps what was
  said. Search scrubs older chunks on the way out; `uv run mc reindex` rewrites them.
- **Editable IT Glossary (`mc glossary` & `/api/glossary`)**: terms live in SQLite
  (`glossary_terms`, migration `0011`) with live Web UI hot-reload into active calls.
  `Glossary.apply()` uses explicit word-boundary variants and safe suffix rules only for
  single-word terms `>= 6` characters (no `snowballstemmer`, preventing false matches on
  short Russian words like «под» vs `Pod`). `MC_GLOSSARY_PATH` seeds an empty table once;
  after that the table is the glossary, and edits to the TOML file are not read.

```bash
uv run mc glossary list
uv run mc glossary add Kubernetes --variants "кубер,кубернетес"
uv run mc glossary apply "посмотрели кубер и под нагрузкой"
uv run mc glossary import-toml bench/glossary.toml
uv run mc glossary delete 1
```

Design and trade-offs: [docs/decisions/0011-glossary-and-secret-redaction.md](docs/decisions/0011-glossary-and-secret-redaction.md).

## Post-Call HITL Agent (GitHub Issues)

Converts verified meeting `action_items` into **GitHub Issues** (GitHub Issues only;
completely disabled in `MC_MODE=demo`). Every action item is keyed deterministically
(`task_key`), its quote is re-verified against transcript segments (`_locate`), secrets are
redacted, and drafts require explicit human review and confirmation before calling the
GitHub API. Created issues record `issue_number` / `issue_url` in SQLite for strict
idempotency (`already_created`) and can be rolled back (comment + close as `not_planned`).

Configure `MC_GITHUB_TOKEN` (stored as `SecretStr`, never logged), `MC_GITHUB_REPO`
(`owner/repo`), and optionally `MC_GITHUB_DEFAULT_LABELS` in `.env`:

```bash
uv run mc issues draft 1                         # generate non-clobbering drafts for meeting #1
uv run mc issues list --meeting 1                # inspect drafts and issue statuses
uv run mc issues edit 1 --title "..." --labels bug,ops
uv run mc issues confirm 1                       # interactive [y/N] confirmation (--yes to skip)
uv run mc issues rollback 1 --reason "duplicate" # comment + close on GitHub, mark rolled_back
```

Design: [docs/decisions/0010-mcp-server-and-hitl-github-agent.md](docs/decisions/0010-mcp-server-and-hitl-github-agent.md).

## Public demo

**Live: [https://217-30-10-236.sslip.io/](https://217-30-10-236.sslip.io/)**. Open the
fictional archive, click an example question (answered from the cache, free), replay a
meeting on the Звонок tab or upload your own text file. Please do not upload private files.

`MC_MODE=demo` turns the same app into a public demo, deployed with Docker and Caddy
([docs/deploy.md](docs/deploy.md)):
- each anonymous visitor gets a sandbox. They see the fictional archive plus their own
  uploads, nobody else sees those, and uploads are deleted after 24 hours;
- the archive is read-only. Its replays, summaries and the example questions come from a
  cache that `mc seed-demo` fills once, so they cost nothing and keep working when the
  budget is spent;
- the daily model budget is a hard cap, also under parallel requests;
- questions per visitor and IP, uploads and running replays per IP, requests per minute,
  open streams, uploads in progress and the visitors' share of the database are limited.

Design and trade-offs: [docs/decisions/0005-public-demo.md](docs/decisions/0005-public-demo.md).

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/). Live calls need the Mac agent (macOS). The
default speech-to-text engine, GigaAM-v4, is PyTorch on the CPU, so it is not tied to Apple
Silicon, but it is measured only there; Whisper and Nemotron need Apple Silicon. Everything
else (tests, search, answers, the web UI, the demo) also runs on Linux and Intel Macs: see
[Without a Mac](#without-a-mac-or-model-keys) below.

```bash
cp .env.example .env         # then put the key of your model provider into .env
uv sync --extra gigaam --extra mlx   # Python 3.12 venv + dependencies + GigaAM (PyTorch);
                             # mlx adds Whisper and Nemotron on Apple Silicon (elsewhere it
                             # installs nothing, which is expected)
uv run pytest                # offline tests, network is blocked; any OS
uv run ruff check src tests && uv run mypy && uv run pytest --cov   # Python CI checks
npx --yes @biomejs/biome@2.6.11 ci . && node --test tests/web/*.test.mjs   # JS CI checks
uv run mc transcribe call.m4a --split-stereo   # left = me, right = them; also indexed
uv run mc ingest docs/ notes.md deck.pptx      # documents into the knowledge base
uv run mc folders add ~/Documents/Проект       # a folder kept in step (see above)
uv run mc search "когда релиз мобилки?"        # hybrid search with citations
uv run mc reindex --meeting 3 --apply-glossary # after a glossary update or re-transcription
uv run mc kb-eval                              # retrieval quality and latency
uv run mc bench-folders                        # folder indexing speed
uv run mc bench-speakers --audio call.wav --reference call.rttm   # voices told apart
uv run mc ask "что решили по релизу?"          # streamed answer with verified citations
uv run mc usage                                # tokens and cost of model calls
uv run mc rag-eval                             # answer quality, refusals, injection, cost
uv run mc seed-demo                            # demo archive + zero-cost cache (asks before paying)
uv run mc serve              # web UI + API at http://127.0.0.1:8765
```

`ask`, `rag-eval`, `seed-demo` and summaries call the model provider set in `.env`
(Claude Haiku 5.5 by default), so they need its key or `ant auth login`;
`MC_LLM_MODEL` picks another model, `MC_LLM_PROVIDER=ollama` runs a local model.
To compare models on price and quality, run the same eval with each one, e.g.
`uv run mc rag-eval --model claude-sonnet-5-5 --yes`: the report has accuracy, refusals,
latency and cost. Every Claude model has a built-in price; for others set
`MC_LLM_PRICE_INPUT_PER_MTOK` and `MC_LLM_PRICE_OUTPUT_PER_MTOK`.
Every command and its options: `uv run mc --help`, `uv run mc <command> --help`
(also `mcp`, `glossary`, `issues`, `import-transcript`, `bench`, `bench-tts`, `db-init`,
`live-feed`).

Configuration is read from `MC_*` environment variables or `.env` (see `.env.example`).
Unknown `MC_*` names are rejected, so a typo cannot silently fall back to a default.
`mc serve` has no `--port`: the address is `MC_API_HOST` / `MC_API_PORT` (local mode
binds loopback only).

Downloaded on first use, then cached: the e5-small embedding model from Hugging Face
(first `ingest`, `search` or `serve` with a question, ~470 MB into the Hugging Face cache),
Silero VAD (first live call, 2 MB) and the CAM++ voice model (first `mc serve`, 29 MB) from
GitHub into `data/models`, pyannote's segmentation model (first `mc serve`, 6 MB) from Hugging
Face into the same place, GigaAM-v4 weights from
Sber's CDN (first transcription, ~490 MB into `~/.cache/gigaam`; Whisper's are ~1.6 GB from
Hugging Face if you choose it). Without network access these steps fail, and the
error names the fake engine that lets you go on without the model.

### Without a Mac or model keys

Fake engines replace speech-to-text, embeddings and the model with deterministic stand-ins,
so the whole app can be tried on any OS with no downloads and no keys. Put this into `.env`:

```bash
MC_STT_ENGINE=fake
MC_EMBEDDING_MODEL=fake
MC_LLM_PROVIDER=fake
MC_GLOSSARY_PATH=
```

Then fill the base with the test corpus and open the UI:

```bash
uv run mc import-transcript bench/kb/meetings/*.md
uv run mc ingest bench/kb/docs
uv run mc serve              # http://127.0.0.1:8765: archive, search, answers, Live replay
```

Answers come from an extractive stand-in, not a model, and live calls need the Mac agent.
The API refuses requests that change something unless they come from the web UI: with
`curl`, send `Origin: http://127.0.0.1:8765` and `X-MC-Client: web`.

## Layout

```
src/meeting_copilot/
  config.py        settings: strict MC_* whitelist, local mode binds loopback only
  db.py            SQLite connection + forward-only migrations (PRAGMA user_version)
  migrations/      0001 meetings, segments; 0002 knowledge base; 0003 llm_usage ledger;
                   0004 meeting summaries; 0005 workspaces, budget reservations, demo cache;
                   0006 ids never reused; 0007 connected folders, folder files, OCR cache;
                   0008 retry count for folder files; 0009 folder notes as codes;
                   0010 the search index reads only what changed;
                   0011 glossary terms, GitHub issue drafts for action items; 0012 the task
                   of a draft, whether it was edited
  constants.py     limits several modules and the web UI agree on (sizes, lengths, 16 kHz)
  notes.py         why a file or folder was not (fully) read: codes, English text
  workspace.py     who sees and changes what: the shared archive and visitor sandboxes
  audio.py         any audio file -> 16 kHz mono float32 tracks; stereo -> me + them
  stt/             speech-to-text engines behind one interface
    base.py          Segment, STTEngine, Whisper hallucination filter
    fake.py          deterministic engine for tests
    gigaam.py        GigaAM-v4 RNN-T (PyTorch, CPU), the default; glossary by replacement
    whisper_mlx.py   Whisper large-v3-turbo (MLX), glossary via initial_prompt
    nemotron_mlx.py  Nemotron 3.5 ASR Streaming 0.6B (MLX), whole-file + streaming
  glossary.py      canonical spellings of project terms + deterministic fixes
  pinned.py        small ONNX models: downloaded once, checked by size and SHA-256
  speakers.py      who is speaking: a voice vector per phrase, voices told apart as they come
  turns.py         where another person takes over inside a phrase
  transcripts.py   tracks -> engine -> glossary -> one timeline -> SQLite; text import
  kb/              knowledge base
    text.py          words, Snowball stems (ru + en), stop words, injection-safe FTS queries
    chunking.py      meetings by time windows, md by headings, txt by paragraphs, pdf by page
    embeddings.py    multilingual-e5-small on ONNX Runtime (CPU), fake embedder for tests
    store.py         ingest_document, import_transcript, reindex_meeting, reindex_all
    search.py        full-text + vector search, RRF fusion, citations, kind filter
    reader.py        file -> parts -> chunks, OCR through its cache
    redact.py        pure-stdlib linear-time secret scrubber ([REDACTED])
    eval.py          recall@k / MRR / latency on bench/kb
  extract/         untrusted files to text: Office parsers with zip/XML limits, PDF
                   scanned-page detection, Vision OCR, the restricted worker process
    ooxml.py         Word / PowerPoint / Excel (what a reader sees: hidden parts left out)
    worker.py        the parsing process: file descriptors in, text out, CPU/time limits
  folders/         connected folders
    scan.py          the walk: no symlinks, hidden or system entries, same inode on open
    sync.py          one pass: unchanged / new / edited / renamed / removed, never on doubt
    watch.py         file-system events as a trigger, debounce, catch-up and rescans
  rag/             grounded answers
    llm.py           provider interface + factory; providers/: claude, openai_compat, fake
    prompt.py        rules, source delimiters, detection of instructions aimed at an AI
    citations.py     quote verification, marker cleanup, link removal, refusal rules
    answer.py        search -> gates -> model stream -> verified answer, as events
    usage.py         prices, cost, ledger, daily budget as an atomic reservation
    eval.py          answer quality / refusals / injection / latency / cost on bench/kb
    summary.py       summary points, decisions, action items verified by quotes
  bench/           STT benchmark: WER, term accuracy, speed, memory, streaming lag;
                   Office / scan generators and the folder indexing benchmark; speakers
  api/             FastAPI, one module per part: meetings (summaries, export, audio jobs),
                   documents, folders, search, glossary, issues, ask (SSE), live sessions
                   (SSE + /context), Mac agent WebSocket; app.py: loopback/Origin/CSRF guard
  mcp/             thin-proxy local read-only MCP server over stdio JSON-RPC 2.0
  agents/          action_items (task_key, shared queries) & HITL GitHub Issues agent
  live.py          live sessions: event log, replay, rolling summary
  capture/         live calls from the Mac agent: Silero VAD, phrase cutting, live speech-to-text
                   with drafts and echo suppression, the WebSocket protocol, `mc live-feed`
  jobs.py          background audio transcription, one job at a time
  ui_text.py       Russian text for errors that reach the web UI or the Mac agent
  demo/            public demo: visitor cookie + sandbox sweeper, rate / stream / question
                   limits, cached answers and replay summaries, `mc seed-demo`
  web/             the UI: Preact + htm ES modules, no build step (vendor/ = libraries
                   and the font; issues.mjs = HITL GitHub Issues panel)
  cli/             `mc` command, one module per group: kb, bench, answers, folders,
                   glossary, issues, mcp, serve, live
bench/
  texts/           reference texts to read aloud
  glossary.toml    project terms and their known misspellings
  kb/              fictional meetings and documents (also Office files and scans)
                   + 26 questions for the search evaluation
  kb/demo_questions.toml  the demo's example questions, answered once by `mc seed-demo`
agent/             the Mac capture agent (Swift, ScreenCaptureKit): the menu bar app and
                   `mc-agent`, one shared call; `swift test`
tests/             pytest + node --test (tests/web/*.test.mjs); real-model tests skipped by default
biome.json         Biome lint & format rules for src/meeting_copilot/web and tests/web
docs/decisions/    architecture decision records (why we chose what we chose)
docs/deploy.md     server requirements and deployment steps of the public demo
docs/live-protocol.md  Live events (SSE) and the Mac agent's WebSocket
Dockerfile, docker-compose.yml, deploy/   the demo image, Caddy (HTTPS), settings templates
```

Data flow of `mc transcribe`:

```
audio file ──PyAV──▶ tracks (me / them / mixed, 16 kHz)
          ──STT engine──▶ segments (start, end, raw text)
          ──glossary──▶ canonical terms ("кубернетис" → "Kubernetes"), raw text kept
          ──sort by time──▶ one transcript ──▶ SQLite (meetings, segments)
```

Data flow of a live call:

```
agent (menu bar or mc-agent): ScreenCaptureKit ─▶ call audio (them) + microphone (me), one clock
   ─▶ 16 kHz mono, 100 ms frames ─WebSocket (loopback, no Origin)─▶ server
server, per channel: Silero VAD ─▶ phrases (pause, or a breath before 15 s)
   ─▶ GigaAM: drafts every 2 s, final at the phrase's end ─▶ echo check ─▶ Live (SSE)
end of call ─▶ meeting saved as text ─▶ search index ─▶ final summary (the audio is dropped)
```

Data flow of search:

```
meeting segments / document ──chunking──▶ chunks (text + locator: time range, page, heading)
   ├─ Snowball stems ──▶ chunks_fts (FTS5, BM25)
   └─ e5 "passage:" ──▶ chunk_vectors (384 float32)
question ──▶ FTS top 30 + vector top 30 ──RRF──▶ top k hits, each with a citation
```

Data flow of a connected folder:

```
watcher event (debounced) / catch-up at start / rescan ─▶ pass over the folder
   walk (dir fds, no symlinks) ─▶ size + mtime unchanged? ─▶ skip, nothing read
   hash ─▶ known content? ─▶ link the path (rename, copy), nothing parsed
   new content ─fd─▶ worker: Office / PDF parsers ─▶ parts (page, slide, sheet rows, section)
              └─▶ scanned pages ─▶ Vision OCR (cache by hash + page)
   ─▶ chunks + e5 vectors in one transaction ─▶ search
   paths gone (complete walk only) ─▶ the document goes with its last path
```

Data flow of an answer:

```
question ─▶ hybrid search (top 6) ─▶ gate: nothing relevant? budget? ──▶ refusal, no tokens
   (on a meeting's page: all of its replies instead of a search; a very long one is searched)
   └─▶ model (Claude documents with citations | "[N]" markers + quotes) ─▶ live deltas
   └─▶ verify every quote against its source, drop the rest, strip links
   └─▶ answer with citations (or refusal) + tokens, cost, latency ─▶ llm_usage ledger
```

## Benchmarks

- Speech-to-text: [bench/README.md](bench/README.md)
- Search: [bench/kb/README.md](bench/kb/README.md)

## Contributing

How to set up, what to run before a pull request and the conventions:
[CONTRIBUTING.md](CONTRIBUTING.md). Changes per version: [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
