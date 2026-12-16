# 0009. Speech-to-text engine: GigaAM-v4 measured against Whisper

- Status: accepted; GigaAM-v4 is the default engine since 2026-12-16 (Whisper was until then)
- Date: 2026-12-14, updated 2026-12-16

## Context

[ADR 0001](0001-stt-engine.md) chose Whisper large-v3-turbo (MLX) over Nemotron 3.5 Streaming.
On 2026-11-27 Sber released GigaAM-v4 (MIT, 238M parameters): a Russian and English model
trained to take both languages in one phrase, with a streaming mode (look-ahead 160, 320 or
640 ms) and no prompt option. Sber reports a Russian WER of 5.99% on its nine test sets
against 16.01% for Whisper large-v3, but part of those sets is internal and none of it has
English IT terms read by this project's author.

GigaAM was added to `mc bench` as engine `gigaam` (official PyTorch package, CPU) and run on
the same two built-in-microphone takes as ADR 0001: `bench/texts/standup_ru.txt`, 37 glossary
terms, take 2 is the hold-out. Machine: MacBook Pro M1 Pro, 32 GB, macOS 27.2.1; torch 2.15.0,
gigaam 1.0.0 (commit 323ca69), mlx-whisper 0.4.3, mlx-audio 0.6.9.

## Results

Batch, one call per recording (glossary: Whisper = prompt + replacement, the others =
replacement):

| | WER take 1 | **WER take 2 (hold-out)** | Terms take 2 | WER take 2, raw | RTF |
|---|---:|---:|---:|---:|---:|
| Whisper turbo (MLX) | 22.5% | 26.9% | 23/37 (62%) | 38.4% | 0.07 |
| Nemotron 0.6B (MLX) | 24.9% | 33.5% | 20/37 (54%) | 39.9% | 0.09 |
| **GigaAM-v4 RNN-T (CPU)** | **17.6%** | **19.4%** | **26/37 (70%)** | **24.6%** | **0.035** |

Streaming, 160 ms chunks, 320 ms look-ahead, no glossary:

| | Compute p50 / p95 per chunk | RTF | Est. live lag | WER take 1 / take 2 |
|---|---:|---:|---:|---:|
| Nemotron 0.6B (MLX) | 4 / 79 ms | 0.22 | ~400 ms | 35.5% / 38.4% |
| GigaAM-v4 (CPU) | 1 / 360 ms | 1.03–1.08 | ~680 ms and growing | 24.0% / 27.5% |

Notes on the numbers:

- Whisper and Nemotron reproduce ADR 0001 to the digit, so the recordings and the pipeline
  are the same as two weeks ago.
- Without the glossary GigaAM's hold-out WER is 24.6% against Whisper's 38.4%: Whisper loses
  most on the take where English terms meet Russian speech.
- GigaAM's remaining misses are English terms in Cyrillic or bent: «Террафорум» (Terraform),
  «стендинг» (staging), «консамбри» (consumer), «центре» (Sentry, the same miss as Whisper's),
  «NX» (nginx), «SLI» (SLA), «аут» (OAuth); Helm and hotfix are missing.
- The weights are about 490 MB (Sber's CDN, cached in `~/.cache/gigaam`); load and warm-up
  took 58.8 s on the first run, download included. The bench measures MLX memory only, so
  GigaAM's memory is not in the table.
- On the CPU the streaming mode does not keep up with real time: RTF above 1 means the live
  text would fall further behind the longer the call goes.

## Reading the decision rule (bench/README)

1. RTF above 0.5 rules an engine out. GigaAM's batch mode passes (0.035); its streaming mode
   on the CPU does not. The live pipeline has transcribed whole phrases cut by VAD since
   ADR 0001 (drafts every 2 s, the final at the phrase's end), so batch is the mode in use:
   a 10 s phrase takes about 0.35 s.
2. Lower hold-out WER with the glossary wins, a gap under 2 points is a tie: GigaAM is
   7.5 points below Whisper.

## Decision

On 2026-12-14, after the reading takes, Whisper large-v3-turbo stayed the default engine (the
author's choice) and GigaAM-v4 went into the code as engine `gigaam` (extra `gigaam`).

On 2026-12-16, after the live check on a third-party standup below, **GigaAM-v4 became the
default engine** (the author's choice). The reasons, in order: it won on both recordings, its
live text comes about 0.4 s sooner and it keeps the engine busy half as long, and the batch
path no longer risks Whisper's skipped turns. What it costs: English terms come out in
Cyrillic unless the glossary replaces them (there is no prompt), the model runs on the CPU
next to the call app instead of the GPU, and the `gigaam` extra brings PyTorch.

Whisper stays one setting away: `MC_STT_ENGINE=whisper-mlx` with `uv sync --extra mlx`.
`mc bench` compares `gigaam,whisper-mlx` by default.

## Live check on a third-party standup (2026-12-16)

The numbers above come from the author reading a known text. The second check was spontaneous
speech: a public video of a real daily standup (SoftOnIT, «Ежедневный Standup в Scrum», 338 s,
a host and seven people, 1C and IT words: БСП, OAuth 2, API, GZIP, OneScript, Vanessa
Automation). The reference is a timed transcript that the author checked by ear (625 words).
The audio stays in `data/bench/daily/` and is not committed (set B in `bench/README.md`).

Same Mac, code at ffcd892, no glossary, no rolling summary. Each engine ran behind its own
`mc serve` and got the recording through `mc live-feed` in real time, three times each,
alternating. Every run of an engine gave byte-identical final text.

| Live, 3 runs each | WER | Latency p50 | p95 | Engine busy | Engine wait p95 |
|---|---:|---:|---:|---:|---:|
| Whisper turbo (MLX) | 12.8% | 1.01–1.23 s | 3.55–3.80 s | 138–163 s | 0.51–0.62 s |
| **GigaAM-v4 (CPU)** | **9.6%** | **0.65–0.70 s** | **3.21–3.26 s** | **78–85 s** | **0.16–0.19 s** |

| `mc bench --no-stream` | WER raw | WER glossary | Terms raw / glossary | RTF |
|---|---:|---:|---:|---:|
| Whisper turbo (MLX) | 17.4% | 17.6% | 2/4 / 2/4 | 0.062–0.074 |
| **GigaAM-v4 (CPU)** | **8.3%** | **7.8%** | 0/4 / 3/4 | 0.090 |

What the numbers hide:

- Most of the live WER gap is filler words. The reference has 32 of them («вот», «ну», «а»,
  «так», «угу»); Whisper drops them (one «вот» alone 12 times), GigaAM writes them down. With
  fillers removed from both sides the live WER is 9.1% for GigaAM and 10.3% for Whisper: a tie
  by the 2-point rule of `bench/README.md`.
- Batch Whisper skipped a whole 49-word turn of the second speaker (71–93 s). The live path
  cuts phrases by VAD and did not lose it.
- GigaAM writes English terms in Cyrillic (API as «апи» three times, GZIP as «джейзип»,
  3G as «триджи», 1С as «один с»); Whisper keeps Latin but bends them too («DAPI»,
  «JZip-жатие», «в Anesse Automation»). Both turn OAuth 2 into «ООЗ 2» / «ООС-2» and
  OneScript into «Uniscript». Replacement through the glossary brings GigaAM to 3/4 terms.
- The latency tail (p95 about 3.2–3.8 s) is nearly the same for both engines although GigaAM
  is busy half as long: long phrases set it (the 10 s soft and 15 s hard limits of ADR 0006),
  not the speed of the engine.
- Safari and WindowServer took 20–70% CPU in four of the six runs; GigaAM's p95 was 3.21 s in
  its clean run and 3.24–3.26 s in the loaded ones.

## Open

- Streaming GigaAM needs a faster backend than PyTorch on the CPU: the official ONNX streaming
  export or the community MLX port `aystream/gigaam-mlx` (its author reports about 17 ms per
  320 ms packet on an M2 Max). Neither is measured here.
- Misspellings for the glossary are taken from take 1 only, so take 2 stays an honest check.
- The headset take and real calls (issue #5) are still to be measured; on a real call,
  check that GigaAM on the CPU keeps up next to Zoom or Meet (engine wait, intake lag).
