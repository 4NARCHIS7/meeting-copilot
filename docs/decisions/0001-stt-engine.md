# 0001. Speech-to-text engine for v1: Whisper large-v3-turbo (MLX)

- Status: accepted; the default engine moved to GigaAM-v4 on 2026-12-16
  ([ADR 0009](0009-stt-engine-gigaam.md))
- Date: 2026-12-01

## Context

v1 transcribes Russian work calls with many English IT terms, locally on a MacBook Pro M1 Pro
(32 GB). Two candidates ran through `mc bench` on the same recordings:

- `mlx-community/whisper-large-v3-turbo` via mlx-whisper 0.4.3 — batch only, accepts a prompt;
- `mlx-community/nemotron-3.5-asr-streaming-0.6b` via mlx-audio 0.6.9 — true streaming,
  no prompt / vocabulary option in the MLX port.

Recordings: the author reading `bench/texts/standup_ru.txt` (346 words, 37 glossary terms)
into the MacBook's built-in microphone, two takes (141 s and 134 s). The glossary was extended
from take 1 only; take 2 is the hold-out.

## Results (glossary applied: Whisper = prompt + replacement, Nemotron = replacement)

| | WER take 1 | **WER take 2 (hold-out)** | Terms take 2 | RTF | Peak memory |
|---|---:|---:|---:|---:|---:|
| **Whisper turbo** | 22.5% | **26.9%** | **23/37 (62%)** | 0.07 | 2.4 GB |
| Nemotron 0.6B | 24.9% | 33.5% | 20/37 (54%) | 0.09 (streaming 0.23) | 2.1 GB |

Notes on the numbers:

- 28–40 errors per take are identical in both engines. The author confirmed these are how the
  text was actually read ("поэтому" for "потому что", the last sentence of take 2 not recorded).
  Excluding them, WER is about 15.5% for Whisper and 21% for Nemotron; the gap is the same.
- Most remaining errors are Russian word endings, typical for a quiet built-in microphone.
- Some term errors turn a term into another real word (GitLab → GitHub, Kubernetes → «кабинет»,
  Sentry → «центре»). A glossary cannot fix these without corrupting correct text.

## Decision

Whisper large-v3-turbo (MLX) is the v1 engine (`MC_STT_ENGINE=whisper-mlx`, the default).
By the rule in `bench/README.md`: both engines are fast enough (RTF < 0.5), and Whisper's
hold-out WER is 6.6 points lower, above the 2-point tie threshold.

## Consequences

- Live text is not streamed word by word. On Day 4 audio is cut into phrases by VAD and each
  phrase is transcribed whole: a line appears roughly 1–2.5 s after the phrase ends, versus
  about 0.4 s with Nemotron streaming.
- Whisper needs `word_timestamps=True`: segment-level times after silence are wrong (a reply at
  4.5 s comes back at 0.0 s), which would misorder "me" and "them" in a two-track call. This
  costs about +60% compute (RTF 0.043 → 0.07), still far below real time.
- Terms that become other real words are left to the LLM stage, which receives the raw text too.
- Nemotron stays in the code for comparison.

## Revisit in v1.5

- Two-pass transcription: Nemotron streaming draft for instant live text, Whisper rewrites each
  phrase when it ends. Both models fit in memory together (about 4.5 GB).
- Re-run the benchmark with a headset recording (`data/bench/a_headset.m4a`) and with real calls
  once Day 4 capture exists; headset audio is what live calls will use.
