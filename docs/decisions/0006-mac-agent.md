# 0006. Live capture on the Mac: a ScreenCaptureKit agent, speech-to-text on the server

- Status: accepted
- Date: 2026-12-05

## Context

Stage 6 is the live transcript of a real call, split into **Я** (my microphone) and
**Собеседник** (the call's audio). The call app can be anything: Zoom, Meet in a browser,
Telegram. macOS has no API for "the other side of the call", so the agent has to take the
system's audio output.

What already existed: Whisper large-v3-turbo on MLX in the Python server (ADR 0001), the
Live screen and its event protocol (ADR 0004, [docs/live-protocol.md](../live-protocol.md)),
saving and indexing a meeting. The constraints set for this stage:
- ScreenCaptureKit for both the call's audio and the microphone;
- Silero VAD on onnxruntime, its weights pinned by SHA-256, neither in git nor in the demo
  image;
- text only: no audio is kept after recognition;
- the audio endpoint is **switched off entirely** in `MC_MODE=demo`, and in local mode
  accepts neither other machines nor web pages from other sites;
- the Linux CI and the demo's Docker build stay green: the Swift part must not touch them.

## Decision

**A thin native agent, everything else on the server.**
- `agent/` is a Swift command-line tool (SwiftPM, macOS 15+, builds with the Command Line
  Tools alone). It captures, converts to 16 kHz mono 16-bit and sends 100 ms frames per
  channel over a WebSocket. It recognises nothing and stores nothing.
- The server does the rest in Python, where the models and the tests already are: speech
  detection, phrases, Whisper, echo suppression, the rolling summary, saving and indexing.
- Rejected: recognition in Swift (WhisperKit) would be a second engine to benchmark and keep
  equal to the first; capture from Python (PyObjC) would put ScreenCaptureKit and its
  permissions behind a Python interpreter, which is harder to grant and to debug.

**ScreenCaptureKit gives both channels from one stream.**
- `.audio` is the whole system's output except the agent's own process
  (`excludesCurrentProcessAudio`), so it works with any call app: "them".
- `.microphone` (new in macOS 15) is the default input device: "me".
- Both buffers carry presentation timestamps of one clock, so the channels line up without
  guessing. The price: the "Screen & System Audio Recording" permission, and a video stream
  the API always produces (2×2 px once a second, dropped).
- Rejected for now: Core Audio process taps (macOS 14.2+) need only "System Audio Recording",
  but are a C API around aggregate devices, and the microphone would then come from a second
  API on a second clock. Virtual devices (BlackHole) need a driver and rerouted output. The
  agent's output would stay the same with taps, so they can replace ScreenCaptureKit later.

**A switch of the input restarts the stream** (v0.3.1, issue #8). When macOS changed the
default input under a running stream (AirPods connecting after the call started), the
stream kept running but its microphone delivered only scraps of speech. The agent
therefore listens for `kAudioHardwarePropertyDefaultInputDevice` and starts a fresh stream
on the new device a second after the last change; the old one is stopped in the background
and its buffers are ignored. Timestamps are host time in both streams, so the timeline goes
on and the gap (a fraction of a second) becomes silence. Stopping a stream never waits more
than 3 s. With AirPods already connected at the start, the microphone works (24 kHz mono
Float32, converted like any other format). A microphone that still sends nothing or only
zeros for 10 s is reported in the terminal and on the Live screen (`capture/health.py`);
`mc-agent --test-audio` checks the sound without the server.

**The first Ctrl+C ends the call** (v0.3.1). It used to hang until a second Ctrl+C, which
left without the agent's summary: the wait for Ctrl+C and the wait for the server's end sat
in a task group, and a group waits for all its children. Now whichever comes first ends the
call (`firstOf`), and the agent prints a summary per channel.

**One timeline per channel.** The first buffer of the call is time zero. Each buffer is
placed by its timestamp: a gap of more than 50 ms is filled with silence (at most 10 s, so a
broken timestamp cannot add hours), smaller jitter is not, and no sample is dropped. A
phrase said at 01:23 has that time in both channels, which the echo check relies on.

**Wire protocol.** `ws://127.0.0.1:8765/api/live/agent`: a JSON `start` (channels, title),
the server answers `started` once its models are loaded; binary frames of one channel byte
plus up to 1 s of PCM; `stop`, answered by `saved` with the meeting id and the call's
statistics. Details: [docs/live-protocol.md](../live-protocol.md).

**The server's pipeline per channel.**
- Silero VAD v6.3 scores every 32 ms window. The ONNX file (2 MB, MIT) is downloaded by the
  first live session into `data/models`, pinned by commit, size and SHA-256 and checked on
  every load. It is in neither git nor the demo image (`.dockerignore` excludes `*.onnx`).
- A phrase ends after 0.6 s of silence. A monologue is cut before 15 s, at the quietest
  window of its last 3 s (a breath), not in the middle of a word: on the test recording
  this took WER from 20.5% to 11.3%. Past 10 s a phrase ends at its first pause over
  0.2 s: the 15 s cut came up to 3 s after the speech it ended (2.4 s measured), so the
  slowest phrases were the monologues. With no quiet window in its last 3 s, the 15 s cut
  waits for the next gap between words (at most 3 s more) instead of splitting a word.
- While a phrase grows, a draft is transcribed every 2 s and shown in grey; the final text
  replaces it when the phrase ends. Whisper runs on one thread for the whole server: MLX
  binds a model's GPU stream to the thread that loaded it.
- A live phrase is decoded once, at temperature 0, within 12 tokens per second of audio.
  Whisper's default retries at higher temperatures, encoder included, took 3-7 s on a few
  seconds of mumbling while the next phrase waited; the budget stops a repetition loop.
- Echo: with loudspeakers the microphone also hears the other side. A "me" phrase that
  overlaps a "them" phrase (within 1 s) and shares at least 60% of its characters is an
  echo. It is never shown; a "me" line shown before the other side's words arrived is taken
  back (an empty final for its id).

**Text only.** A phrase's audio lives in memory until it is transcribed, then it is dropped.
At the end the meeting is saved as text (source `live`) and its search index built, then the
final summary is written and stored. Neither the agent nor the server writes audio.

**The endpoint does not exist in the demo and is narrow in local mode.**
- `MC_MODE=demo`: the route is not registered, and uvicorn runs with `ws="none"`, so an
  upgrade request is an ordinary GET and gets **404**. Tested on a real uvicorn, and in CI
  on the built demo image.
- Local mode, before the handshake (refusals are HTTP 403):
  - the `Host` header is a loopback name (no DNS rebinding);
  - the client address is loopback (no other machine);
  - **no `Origin` header**: a browser always sends one on a WebSocket, a native client does
    not, so a page from another site cannot open the endpoint even on this Mac;
  - `X-MC-Client: agent`.
- One call at a time (409 to a second agent, also while the first one is loading models).
  Messages are at most 1 MiB (uvicorn drops larger ones), a call at most 4 hours, the
  `start` must come within 10 s.
- This is not authentication against programs on the same Mac: any local process could
  connect, just as it could read the database file. The threat model is web pages and the
  network.

**`mc live-feed`.** Plays a recording into the same endpoint at real time (or faster), as if
it came from the agent. It tests the whole server path without a microphone and prints the
word error rate against a reference text and the latency.

**CI.** The Linux job is unchanged. A `macos-15` workflow builds the agent in release and
runs `swift test` (wire format, timeline, options, level meter) whenever `agent/` changes;
Python-only changes do not wait for a macOS runner. A Docker job builds the demo
image, checks that nothing of the agent or Silero is inside, starts it and expects 404 for
a WebSocket upgrade on `/api/live/agent`.

## Measurements

On an M1 Pro, with Whisper large-v3-turbo (MLX) and Silero VAD, through `mc live-feed` (the
server path without the agent):
- a two-voice standup (synthesised speech) at 2× speed: WER 11.3%, text p50 2.3 s and p95
  2.8 s after the end of a phrase;
- a stereo file where the "me" channel is the other side 80 ms later at 40% volume (a
  loudspeaker echo), real time: 3 echoes dropped, no «Я» line ever shown.

**Settled drafts (issue #4, 14–15.12.2026).** A phrase's final audio is complete `pad_s`
after its last speech, so it is now transcribed during the `min_silence_s` wait and the
final reuses that text. Measured on the same M1 Pro with a real recording (the standup text
read into the built-in microphone, mono, 141.5 s, 14 phrases), real time, no summary, three
runs per version alternating, both servers warm:

| | main before (851aa23) | settled drafts (PR 19) |
|---|---|---|
| WER | 22.0% | 22.0% |
| text p50 after the end of a phrase | 1.64–1.69 s | 1.07–1.10 s |
| slowest phrase (p95 = max with 14 phrases) | 3.67–3.71 s | 3.91–3.95 s |
| finals already transcribed in the pause | — | 9 of 14 |
| speech engine passes / busy | 81 / 65 s | 82 / 65–66 s |
| audio intake behind real time, at most | 0.02–0.03 s | 0.03–0.06 s |
| last phrases after the stop | 1.1–1.3 s | 0.3 s |

The median falls by 0.57 s and accuracy is unchanged; the drafts cost one extra pass. The
slowest phrase is 0.25 s slower in every run: one phrase of 14, so this is a single
observation, not yet a trend. The latency counts from the moment the end of the speech was
taken in; the intake lag, now reported by `mc live-feed`, shows the server keeps up with real
time, so nothing is hidden by that. The first call of a fresh server also loads its models
before it answers `started` (tens of seconds, and very variable): it delays the start of the
call, not its text.

**The slowest phrases (PR 26, 15.12.2026).** A per-phrase breakdown of both recordings
found three causes of the tail: the 15 s monologue cut, which handed its final out up to
2.5 s after the speech it ended and decoded it from scratch; finals waiting for a draft
of nearly the same audio on the engine; and Whisper's retries at higher temperatures on a
few seconds of mumbling (3.1–6.9 s passes, the next phrase waiting). Since then a phrase
past 10 s ends at its first pause over 0.2 s, at its settled draft's end, and a live phrase
is decoded once within a token budget, and a monologue with no breath at the 15 s limit
runs on to the next gap between words (at most 3 s more) instead of splitting a word. Same
Mac and method, no heavy app running (checked before each pair of runs), the standup
recording above (three runs per version) and a second one (133.7 s, 12 phrases, two runs):

| | before (141f48b), rec. 1 | after (77ad0bf), rec. 1 | before, rec. 2 | after, rec. 2 |
|---|---|---|---|---|
| WER | 22.0% | 20.8% | 30.1% | 26.3% |
| text p50 after the end of a phrase | 1.00–1.03 s | 1.02–1.09 s | 1.04–1.09 s | 1.10–1.16 s |
| slowest phrase (p95 = max) | 3.97 s | 1.62–1.72 s | 2.50–2.53 s | 2.03–2.13 s |
| speech engine passes / busy | 82 / 64–65 s | 71 / 55–58 s | 71 / 59–60 s | 63 / 51–54 s |
| finals' wait for a busy engine, at most | — | 0.53–0.57 s | — | 0.55–0.58 s |

The median is unchanged; the slowest phrase is 2.3 s faster on the first recording and
0.4 s on the second, and the engine works 15% less. A phrase ended by a short pause is
handed out 0.2–0.3 s after its speech, where the 15 s cut took 1.6–2.5 s. The token budget
truncated nothing (the longest phrase used 103 of 204 tokens), and the final texts are the
same in every run: the retries at random temperatures were also why the old version's text
of one unintelligible phrase changed between server runs. What is left: a draft already on
the engine when a phrase ends (up to ~0.6 s), and monologues with no pause, cut at 15 s.
One short pause (256 ms) splits a spelled-out abbreviation ("NX") between two phrases; a
threshold above it would also lose two pauses of 224 ms between sentences, so it stays at
0.2 s.

## Consequences

- A call is transcribed live and lands in the archive and the search index like any other
  meeting; the Live tab opens it by itself.
- The Mac needs two permissions, granted to the terminal that runs the agent (a command-line
  tool has no bundle of its own). A signed `.app` would hold them itself: done in ADR 0008,
  the menu bar app.
- System audio is the whole Mac: a video with speech playing during the call ends up in
  «Собеседник». Everyone on the other side is one speaker (told apart since ADR 0013).
- Text appears about 1 s after a phrase ends (p50; the slowest phrases about 2 s), because
  Whisper transcribes whole phrases, now during the pause that ends them. A streaming engine
  (Nemotron, ADR 0001) could lower that further; not needed for v1.
- The demo stays as it was: no audio intake, no VAD model, no Swift in the image.
