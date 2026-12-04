# mc-agent: live capture on the Mac

A small command-line tool that records a call on this Mac and streams it to the local
Meeting Copilot server (`mc serve`). Speech recognition, the transcript and saving all
happen on the server; the agent only captures, converts and sends.

- **Собеседник** (`them`): the call's audio, i.e. everything the Mac plays (Zoom, Meet in a
  browser, Telegram, any app), except the agent's own sound.
- **Я** (`me`): the microphone, the system's default input device.

Both come from one ScreenCaptureKit stream, so they share one clock. Each channel is
converted to 16 kHz mono 16-bit and sent in 100 ms frames over a WebSocket
([docs/live-protocol.md](../docs/live-protocol.md), "The Mac agent's WebSocket"). **No
audio is written anywhere**: the server keeps a phrase in memory until it is transcribed and
saves only the text.

## Requirements

- macOS 15 or newer (ScreenCaptureKit captures the microphone from macOS 15 on).
- Apple Silicon, for the server's speech-to-text (`uv sync --extra mlx`).
- Swift 6: the Xcode Command Line Tools are enough (`xcode-select --install`), Xcode is not
  needed.

## Build

```bash
cd agent
swift build -c release      # -> agent/.build/release/mc-agent
swift test                  # wire format, timeline, options, level meter
```

## Use

```bash
uv run mc serve                                    # terminal 1: the server (local mode)
agent/.build/release/mc-agent --check              # terminal 2: is the server there?
agent/.build/release/mc-agent --title "Планёрка"   # record a call
```

Open http://127.0.0.1:8765, tab **Live**: the call appears there by itself, with the badge
«звонок с Mac». Lines in grey italics are drafts that are still being spoken; they turn into
final text when the phrase ends.

**Ctrl+C** ends the call: the server transcribes the last phrases, saves the meeting to the
archive, indexes it for search and prints a link. A second Ctrl+C leaves at once (the server
still saves what it received). **Остановить** on the Live tab ends the call too.

| Option | |
|---|---|
| `--title TEXT` | meeting title (default «Звонок dd.mm.yyyy hh:mm») |
| `--no-mic` | only the call's audio |
| `--no-system` | only the microphone (e.g. dictation) |
| `--no-summary` | no rolling summary, so no language model calls |
| `--server URL` | another port: `ws://127.0.0.1:PORT/api/live/agent` |
| `--check` | only check the connection: records nothing, needs no permission |

Headphones give the cleanest transcript. With speakers the microphone also hears the other
side; the server recognises such echoes and drops them (they are counted in the final
report as «Эхо динамиков убрано»).

## Permissions

macOS asks once, for the **terminal app** that runs the agent (Terminal, iTerm, the
terminal of your editor), not for `mc-agent` itself:

1. **Microphone**: a system dialog appears on the first run; allow it.
2. **Screen & System Audio Recording** («Запись экрана и системного звука»): macOS gives
   system audio only together with this permission. On the first run the agent opens the
   request and stops. Turn your terminal on in *System Settings → Privacy & Security →
   Screen & System Audio Recording*, quit the terminal completely (Cmd+Q), open it again and
   run the agent again.

No video is recorded: ScreenCaptureKit always produces a video stream, so the agent asks
for a 2×2 pixel picture once a second and drops it.

## When the server refuses

| Message | Why |
|---|---|
| `Нет связи … Запущен ли uv run mc serve?` | the server is not running, or on another port (`--server`) |
| `сервер отказал (403)` | not loopback, a demo server, or the wrong path; the endpoint accepts only this Mac and only the agent |
| `на сервере нет приёма звонков (404)` | `MC_MODE=demo`: the public demo has no audio intake at all |
| `сервер уже записывает другой звонок (409)` | one call at a time; stop the other one first |

## How it works

```
ScreenCaptureKit stream ── .audio ──────▶ Converter ──▶ Timeline ──▶ frames "them" ─┐
  (one clock)           └─ .microphone ─▶ Converter ──▶ Timeline ──▶ frames "me" ───┴▶ WebSocket
```

- `Converter`: AVAudioConverter from the stream's format (48 kHz stereo for system audio,
  the device's own format for the microphone) to 16 kHz mono Int16. Rebuilt if the input
  format changes mid-call.
- `Timeline`: places each buffer by its presentation time; the first buffer of the call is
  time zero. A gap of more than 50 ms is filled with silence (up to 10 s), smaller jitter is
  not, and no sample is ever dropped. So a phrase said at 01:23 has the same time in both
  channels, which the server's echo check relies on.
- `Link`: URLSession's WebSocket. It sends no `Origin` header and adds `X-MC-Client: agent`:
  that is how the server tells the agent from a web page.

`Sources/AgentCore` holds everything that needs no microphone, screen or network and is
covered by `swift test`; `Sources/mc-agent` holds ScreenCaptureKit, AVFoundation and
URLSession.

## Known limits

- System audio is the whole Mac: a video or a song with words playing during the call ends
  up in the transcript as «Собеседник» too (sounds without speech are skipped).
- All other participants are one channel, «Собеседник»; they are not told apart.
- Text appears 2–4 s after a phrase ends: Whisper transcribes whole phrases.
- The permission belongs to the terminal app, because the agent is a command-line tool, not
  a signed app bundle.
