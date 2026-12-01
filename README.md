# Meeting Copilot

A meeting assistant for work calls: captures your microphone and the call's system audio on
a Mac, shows a live transcript split into **Me / Them**, keeps a rolling summary and answers
questions over past meetings and uploaded documents, always citing the source and timestamp.

The web part (backend + database + UI) also runs as a public demo on an ordinary Linux server
without a GPU.

> Status: **Day 1 of 6** — project skeleton, SQLite storage, speech-to-text engines and the
> STT benchmark. Live capture, RAG and the web UI arrive in later stages.

**Speech-to-text engine for v1: Whisper large-v3-turbo (MLX).** Chosen by measurement on real
recordings: 26.9% WER and 62% of terms correct on the hold-out take, versus 33.5% and 54% for
NVIDIA Nemotron 3.5 ASR 0.6B. Numbers, caveats and trade-offs:
[docs/decisions/0001-stt-engine.md](docs/decisions/0001-stt-engine.md).

## Quick start

Requirements: macOS on Apple Silicon (for local speech-to-text), [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra mlx          # Python 3.12 venv + dependencies (+ MLX engines on Apple Silicon)
uv run pytest                # offline tests, network is blocked
uv run mc transcribe call.m4a --split-stereo   # left = me, right = them
uv run mc serve              # API on http://127.0.0.1:8765/healthz
```

Configuration is read from `MC_*` environment variables or `.env` (see `.env.example`).
Unknown `MC_*` names are rejected, so a typo cannot silently fall back to a default.

## Layout (Day 1)

```
src/meeting_copilot/
  config.py        settings: strict MC_* whitelist, local mode binds loopback only
  db.py            SQLite connection + forward-only migrations (PRAGMA user_version)
  migrations/      0001: meetings, segments (channel me/them/mixed, speaker reserved)
  audio.py         any audio file -> 16 kHz mono float32 tracks; stereo -> me + them
  stt/             speech-to-text engines behind one interface
    base.py          Segment, STTEngine, Whisper hallucination filter
    fake.py          deterministic engine for tests
    whisper_mlx.py   Whisper large-v3-turbo (MLX), glossary via initial_prompt
    nemotron_mlx.py  Nemotron 3.5 ASR Streaming 0.6B (MLX), whole-file + streaming
  glossary.py      canonical spellings of project terms + deterministic fixes
  transcripts.py   tracks -> engine -> glossary -> one timeline -> SQLite
  bench/           STT benchmark: WER, term accuracy, speed, memory, streaming lag
  api.py           FastAPI app (Day 1: /healthz only)
  cli.py           `mc` command
bench/
  texts/           reference texts to read aloud
  glossary.toml    project terms and their known misspellings
tests/             pytest; real-model tests are marked `mlx` and skipped by default
docs/decisions/    architecture decision records (why we chose what we chose)
```

Data flow of `mc transcribe`:

```
audio file ──PyAV──▶ tracks (me / them / mixed, 16 kHz)
          ──STT engine──▶ segments (start, end, raw text)
          ──glossary──▶ canonical terms ("кубернетис" → "Kubernetes"), raw text kept
          ──sort by time──▶ one transcript ──▶ SQLite (meetings, segments)
```

## STT benchmark

See [bench/README.md](bench/README.md).
