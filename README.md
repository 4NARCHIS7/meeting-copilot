# Meeting Copilot

A meeting assistant for work calls: captures your microphone and the call's system audio on
a Mac, shows a live transcript split into **Me / Them**, keeps a rolling summary and answers
questions over past meetings and uploaded documents, always citing the source and timestamp.

The web part (backend + database + UI) also runs as a public demo on an ordinary Linux server
without a GPU.

> Status: **Day 2 of 6** — speech-to-text and the STT benchmark (Day 1); knowledge base with
> hybrid search over meetings and documents (Day 2). Answers with citations, live capture and
> the web UI arrive in later stages.

**Speech-to-text engine for v1: Whisper large-v3-turbo (MLX).** Chosen by measurement on real
recordings: 26.9% WER and 62% of terms correct on the hold-out take, versus 33.5% and 54% for
NVIDIA Nemotron 3.5 ASR 0.6B. Numbers, caveats and trade-offs:
[docs/decisions/0001-stt-engine.md](docs/decisions/0001-stt-engine.md).

**Search: SQLite FTS5 over Snowball stems + multilingual-e5-small vectors, fused with RRF.**
On the evaluation corpus: hybrid recall@5 94%, recall@1 65%, p95 latency 5 ms. Design and
known weak spots: [docs/decisions/0002-knowledge-base-search.md](docs/decisions/0002-knowledge-base-search.md).

## Quick start

Requirements: macOS on Apple Silicon (for local speech-to-text), [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra mlx          # Python 3.12 venv + dependencies (+ MLX engines on Apple Silicon)
uv run pytest                # offline tests, network is blocked
uv run mc transcribe call.m4a --split-stereo   # left = me, right = them; also indexed
uv run mc ingest docs/ notes.md spec.pdf       # .md / .txt / .pdf into the knowledge base
uv run mc search "когда релиз мобилки?"        # hybrid search with citations
uv run mc reindex --meeting 3 --apply-glossary # after a glossary update or re-transcription
uv run mc kb-eval                              # retrieval quality and latency
uv run mc serve              # API on http://127.0.0.1:8765/healthz
```

Configuration is read from `MC_*` environment variables or `.env` (see `.env.example`).
Unknown `MC_*` names are rejected, so a typo cannot silently fall back to a default.

## Layout

```
src/meeting_copilot/
  config.py        settings: strict MC_* whitelist, local mode binds loopback only
  db.py            SQLite connection + forward-only migrations (PRAGMA user_version)
  migrations/      0001 meetings, segments; 0002 documents, chunks, FTS5, vectors
  audio.py         any audio file -> 16 kHz mono float32 tracks; stereo -> me + them
  stt/             speech-to-text engines behind one interface
    base.py          Segment, STTEngine, Whisper hallucination filter
    fake.py          deterministic engine for tests
    whisper_mlx.py   Whisper large-v3-turbo (MLX), glossary via initial_prompt
    nemotron_mlx.py  Nemotron 3.5 ASR Streaming 0.6B (MLX), whole-file + streaming
  glossary.py      canonical spellings of project terms + deterministic fixes
  transcripts.py   tracks -> engine -> glossary -> one timeline -> SQLite; text import
  kb/              knowledge base
    text.py          words, Snowball stems (ru + en), stop words, injection-safe FTS queries
    chunking.py      meetings by time windows, md by headings, txt by paragraphs, pdf by page
    embeddings.py    multilingual-e5-small on ONNX Runtime (CPU), fake embedder for tests
    store.py         ingest_document, import_transcript, reindex_meeting, reindex_all
    search.py        full-text + vector search, RRF fusion, citations
    eval.py          recall@k / MRR / latency on bench/kb
  bench/           STT benchmark: WER, term accuracy, speed, memory, streaming lag
  api.py           FastAPI app (Day 1: /healthz only)
  cli.py           `mc` command
bench/
  texts/           reference texts to read aloud
  glossary.toml    project terms and their known misspellings
  kb/              fictional meetings and documents + 20 questions for the search evaluation
tests/             pytest; real-model tests are marked `mlx` / `models`, skipped by default
docs/decisions/    architecture decision records (why we chose what we chose)
```

Data flow of `mc transcribe`:

```
audio file ──PyAV──▶ tracks (me / them / mixed, 16 kHz)
          ──STT engine──▶ segments (start, end, raw text)
          ──glossary──▶ canonical terms ("кубернетис" → "Kubernetes"), raw text kept
          ──sort by time──▶ one transcript ──▶ SQLite (meetings, segments)
```

Data flow of search:

```
meeting segments / document ──chunking──▶ chunks (text + locator: time range, page, heading)
   ├─ Snowball stems ──▶ chunks_fts (FTS5, BM25)
   └─ e5 "passage:" ──▶ chunk_vectors (384 float32)
question ──▶ FTS top 30 + vector top 30 ──RRF──▶ top k hits, each with a citation
```

## Benchmarks

- Speech-to-text: [bench/README.md](bench/README.md)
- Search: [bench/kb/README.md](bench/kb/README.md)
