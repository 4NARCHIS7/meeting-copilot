# STT benchmark

Goal of Day 1: choose **one** speech-to-text engine for v1 by measurement, not by reputation.
Candidates: Whisper large-v3-turbo (MLX) and NVIDIA Nemotron 3.5 ASR Streaming 0.6B (MLX).
Added in December 2026: GigaAM-v4 RNN-T (Sber, MIT, 238M), a Russian and English model,
through its official PyTorch package on the CPU (engine `gigaam`, extra `gigaam`).

## What is measured

| Metric | Meaning |
|---|---|
| WER | word error rate after lower-casing, ё→е and dropping punctuation |
| Terms | glossary terms spelled exactly as in `glossary.toml` (strict: "Кубернетис" ≠ "Kubernetes") |
| RTF | transcription time / audio duration; below 1 is faster than real time |
| Peak MLX memory | GPU memory used by the model during transcription (MLX engines only) |
| Streaming lag | Nemotron and GigaAM: look-ahead + p95 compute per 160 ms chunk ≈ how late live text trails speech |

Each engine is scored twice: `raw`, and `glossary` with every glossary mechanism it supports
(Whisper: prompt hint + replacement; Nemotron and GigaAM: replacement only, neither takes a
prompt).

## Recordings

Recordings live in `data/bench/` (ignored by git). Never commit them.

**Set A — reading with a known text (exact WER).**
Read `texts/standup_ru.txt` aloud in QuickTime Player → File → New Audio Recording.
Read naturally, as in a real call: say the English terms the way you normally say them.
Make two takes, 4–5 minutes each:

- `data/bench/a_headset.m4a` — headset / AirPods microphone;
- `data/bench/a_builtin_1.m4a`, `a_builtin_2.m4a` — the MacBook's built-in microphone (recorded).

**Set B — spontaneous speech (optional, 8–10 min).** A fragment of a public Russian IT talk
with human-made subtitles, saved as `data/bench/b_talk.m4a` with the subtitle text as
`data/bench/b_talk.txt`. Use it locally only: third-party audio is not ours to publish.
Measured on 2026-12-16 with a 5.6-minute public standup (`data/bench/daily/standup.wav`,
eight speakers), live and batch: [ADR 0009](../docs/decisions/0009-stt-engine-gigaam.md).

**Synthetic smoke test.** Before recording anything, check the pipeline end to end with the
macOS voice Milena. Its WER is optimistic and says nothing about real calls.

## Commands

```bash
uv run mc bench-tts                                        # data/bench/tts_milena.wav
uv run mc bench --audio data/bench/tts_milena.wav --reference bench/texts/standup_ru.txt
uv run mc bench --audio data/bench/a_builtin_1.m4a --audio data/bench/a_builtin_2.m4a \
    --reference bench/texts/standup_ru.txt
uv run mc bench --audio data/bench/b_talk.m4a --reference data/bench/b_talk.txt   # set B
```

One run takes one reference text, so set B is scored by a separate command.

The default engine list is `gigaam,whisper-mlx` (GigaAM is the default engine since
2026-12-16, ADR 0009). To add Nemotron (the first run downloads about 490 MB of GigaAM weights
from Sber's CDN into `~/.cache/gigaam`):

```bash
uv sync --extra mlx --extra gigaam
uv run mc bench --engines whisper-mlx,nemotron-mlx,gigaam \
    --audio data/bench/a_builtin_1.m4a --audio data/bench/a_builtin_2.m4a \
    --reference bench/texts/standup_ru.txt
```

Reports are written to `data/bench/reports/stt-<time>.md` (tables + full transcripts) and
`.json` (raw numbers).

## Decision rule for v1

1. Discard an engine whose streaming or batch RTF is above 0.5 (no headroom for two tracks).
2. Among the rest, pick the lower **WER with glossary** on set A; a gap under 2 points is a tie.
3. On a tie, prefer the engine that streams (Nemotron): live text appears while you speak.
4. If an engine misses the same term consistently, add the misspelling to `glossary.toml`
   and re-run; do not tune the glossary on set B, so set B stays an honest check.

## Who spoke when

`mc bench-speakers` tells the voices of a recording apart as a live call does and scores it
against a record of who spoke when (RTTM, or CSV with `start,end,speaker` in seconds):

```bash
uv run mc bench-speakers --audio data/bench/ami/ES2004a.wav --reference data/bench/ami/ES2004a.rttm
```

The AMI meetings are at <https://groups.inf.ed.ac.uk/ami/download/> (headset mix), their RTTM
files in [AMI-diarization-setup](https://github.com/pyannote/AMI-diarization-setup)
(`only_words`). The same headset mixes are on Hugging Face, in `diarizers-community/ami` (`ihm`).
Numbers: [ADR 0014](../docs/decisions/0014-speaker-turns.md), before phrases were cut where the
speaker changes [ADR 0013](../docs/decisions/0013-speakers.md).

## Result (2026-12-01)

Whisper large-v3-turbo won on the author's built-in-microphone takes: hold-out WER 26.9% vs
33.5%, terms 62% vs 54%. Full table and consequences:
[docs/decisions/0001-stt-engine.md](../docs/decisions/0001-stt-engine.md).
Still to record: the headset take, `data/bench/a_headset.m4a`.

## Result (2026-12-16)

GigaAM-v4 became the default engine: lower WER on the author's hold-out take (19.4% against
Whisper's 26.9%) and on a public eight-speaker standup played live (9.6% against 12.8%), with
live text about 0.4 s sooner. [ADR 0009](../docs/decisions/0009-stt-engine-gigaam.md).

## Result (2026-12-14)

GigaAM-v4 on the CPU beat both on the same takes: hold-out WER 19.4% vs Whisper's 26.9%,
terms 70% vs 62%, twice as fast in batch (RTF 0.035). Its streaming mode does not keep up
with real time on the CPU, which the phrase-based live pipeline does not need. Whisper stays
the default by the author's choice; GigaAM is one setting away. Full table:
[docs/decisions/0009-stt-engine-gigaam.md](../docs/decisions/0009-stt-engine-gigaam.md).
