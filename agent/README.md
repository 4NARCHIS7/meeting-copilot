# Live capture on the Mac: the app and mc-agent

Records a call on this Mac and streams it to the local Meeting Copilot server
(`mc serve`). Speech recognition, the transcript and saving all happen on the server; the
agent only captures, converts and sends. Two front ends run the same call:

- **Meeting Copilot, the app**: a window with the web UI and one button that starts and
  ends a call, and the same button in the menu bar. It starts the server itself when none is
  running, and holds the macOS permissions itself.
- **`mc-agent`**, a command-line tool: the same call from a terminal, plus `--check` and
  `--test-audio`.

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
- The server's speech-to-text: GigaAM-v4 on the CPU (`uv sync --extra gigaam`), measured on
  Apple Silicon; Whisper, if chosen, needs Apple Silicon (`uv sync --extra mlx`).
- Swift 6: the Xcode Command Line Tools are enough (`xcode-select --install`), Xcode is not
  needed.

## The app

### Build and install

```bash
agent/app/make-app.sh --install        # -> /Applications/Meeting Copilot.app
open "/Applications/Meeting Copilot.app"
```

Without `--install` the app stays in `agent/.build/Meeting Copilot.app`. The script builds
the `mc-menubar` product, wraps it in an app bundle and signs it ad hoc: no Apple Developer
account is needed, but the app is for this Mac, not for handing out (not notarized).

### Use

The window opens with the app: the call's controls in a bar on top (a meeting title,
optional, which channels to record, and **Начать звонок**) and the web UI under it. The
waveform in the menu bar has the same controls, for when another app is in front.

- **The window** opens on «Вопрос» and moves to «Звонок» when a call begins, without coming
  to the front. ⌘1 to ⌘4 open «Вопрос», «Звонок», «Архив» and «База знаний», ⌘R reloads the
  page, ⇧⌘B opens «Звонок» in the browser. Links to other sites open there too. The bar
  follows the theme picked in the web UI. Closing the window (⌘W) ends nothing: the menu bar
  item, the server and a call go on, and the Dock icon or ⌘O brings the window back on the
  page where it was.
- **The server.** If no server answers on `127.0.0.1:8765`, the app runs `uv run mc serve`
  in the clone it was built from, as soon as its window opens, and shows the page when it
  answers. Its output goes to `~/Library/Logs/Meeting Copilot/server.log`. That server stops
  when the app quits; a server you started in a terminal is never touched. An environment you
  set up (`uv sync …`) is used as it is (`uv run --no-sync`): after a `git pull` that changes
  the dependencies, run your `uv sync` again. In a clone with no environment yet, the app
  sets one up with GigaAM and OCR (`--extra gigaam --extra ocr`).
- **During the call** the menu bar shows its time, the window and the menu show both
  channels' levels and the same warnings as the terminal (a silent microphone, a switched
  input). **Закончить звонок** ends it; **Остановить** on the web does too.
- **At the end** both show what the server saved and **Открыть встречу #N**. Quitting the
  app mid-call ends the call properly first.
- **If the server stops**, the page says that the connection is lost; ⌘1 to ⌘4 or bringing
  the window back starts it again.

### Permissions

They belong to the app, «Meeting Copilot», not to a terminal:

1. **Microphone**: a system dialog on the first call.
2. **Screen & System Audio Recording**: on the first call macOS shows its request and the
   window and the menu say what is missing. Turn on Meeting Copilot in *System Settings →
   Privacy & Security → Screen & System Audio Recording*, then press **Перезапустить
   приложение**: macOS gives this permission to an app only when it starts.

The ad hoc signature changes with every build, and macOS ties the permissions to it: after a
rebuild it may ask again. If the switch is on but the app still has no access, remove
Meeting Copilot from the list (the "−" button) and allow it anew. To keep the permissions
across rebuilds, sign with a certificate of your own: create one once in Keychain Access
(*Certificate Assistant → Create a Certificate…*, type *Code Signing*, for example
«Meeting Copilot Local») and build with
`CODESIGN_IDENTITY="Meeting Copilot Local" agent/app/make-app.sh --install`.

### Settings

The defaults fit a Mac where the app was built from a clone of the repository. Otherwise:

```bash
# the server on another port (MC_API_PORT in .env)
defaults write io.github.4narchis7.meeting-copilot server ws://127.0.0.1:PORT/api/live/agent
# the clone to start `uv run mc serve` in
defaults write io.github.4narchis7.meeting-copilot projectFolder /path/to/meeting-copilot
```

## The command line: mc-agent

### Build

```bash
cd agent
swift build -c release      # -> agent/.build/release/mc-agent (and mc-menubar)
swift test                  # wire format, timeline, options, level meter, audio formats,
                            # timing, the channel watch, the menu's states
```

### Use

```bash
uv run mc serve                                    # terminal 1: the server (local mode)
agent/.build/release/mc-agent --check              # terminal 2: is the server there?
agent/.build/release/mc-agent --title "Планёрка"   # record a call
```

Open http://127.0.0.1:8765, page **Звонок**: the call appears there by itself, as «Идёт звонок
с Mac». Grey lines on a tinted background are drafts that are still being spoken; they turn
into final text when the phrase ends.

**Ctrl+C** ends the call: the server transcribes the last phrases, saves the meeting to the
archive, indexes it for search and prints a link. A second Ctrl+C leaves at once (the server
still saves what it received). Before the recording begins (the server still loading its
models), Ctrl+C cancels the call. **Остановить** on the Звонок tab ends the call too.

| Option | |
|---|---|
| `--title TEXT` | meeting title (default «Звонок dd.mm.yyyy hh:mm») |
| `--no-mic` | only the call's audio |
| `--no-system` | only the microphone (e.g. dictation) |
| `--no-summary` | no rolling summary, so no language model calls |
| `--server URL` | another port: `ws://127.0.0.1:PORT/api/live/agent` |
| `--check` | only check the connection: records nothing, needs no permission |
| `--test-audio` | only check the sound of this Mac, without the server: see below |

Headphones give the cleanest transcript. With speakers the microphone also hears the other
side; the server recognises such echoes and drops them (they are counted in the final
report as «Эхо динамиков убрано»).

### Permissions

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

## When your side is missing

A working microphone always hears some noise. If the «я» channel sends nothing, or only
exact zeros, for 10 s during a call, the agent prints a warning in the terminal with the
input device it uses (the menu bar app shows it in its menu and a warning sign in the menu
bar), and the Звонок tab shows the same warning, so a call is not recorded without your
side unnoticed. They say so again when the sound is back.

`mc-agent --test-audio` checks the sound without the server and sends nothing anywhere:
6 s through ScreenCaptureKit, as in a call, then 6 s of the microphone straight from Core
Audio, then one summary per channel (buffers, format, whether there was sound), meant to
be pasted into a bug report. Play a video during the first part to check the call's audio
too.

**Switching the microphone mid-call** (AirPods connecting after the call started,
headphones unplugged, a choice in *System Settings → Sound → Input*): the agent prints
«Вход сменился» and restarts the capture on the new device; the call's clock goes on, the
gap of a fraction of a second is silence. A ScreenCaptureKit stream that saw its input
switch under it delivered only scraps of the microphone
([#8](https://github.com/4NARCHIS7/meeting-copilot/issues/8)), so it is not kept. The agent
also prints a line when the microphone's format changes, and at the end of the call one
summary per channel, like `--test-audio`.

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
  format changes mid-call. A buffer that gives no samples is counted with its reason in
  `ChannelHealth`, which the warnings and `--test-audio` read.
- `Timeline`: places each buffer by its presentation time; the first buffer of the call is
  time zero. A gap of more than 50 ms is filled with silence (up to 10 s), smaller jitter is
  not, and no sample is ever dropped. So a phrase said at 01:23 has the same time in both
  channels, which the server's echo check relies on.
- `Link`: URLSession's WebSocket. It sends no `Origin` header and adds `X-MC-Client: agent`:
  that is how the server tells the agent from a web page.
- `Call`: one call from start to end (the handshake, the capture, a restart when the input
  switches, the 10 s watch over each channel, the end). It reports each step as a
  `CallEvent`; the terminal prints them, the menu bar app turns them into its `MenuModel`.

| Folder | |
|---|---|
| `Sources/AgentCore` | everything that needs no microphone, screen or network: the wire format, timeline, level meter, the channel watch, the menu's states and wording; covered by `swift test` |
| `Sources/AgentMac` | the call on this Mac: ScreenCaptureKit, Core Audio, URLSession |
| `Sources/mc-agent` | the command line |
| `Sources/MenuBar` | the app: its window (`WKWebView` with the call's bar), the menu bar item (SwiftUI `MenuBarExtra`) and the server it starts |
| `app/` | the app bundle's `Info.plist` and `make-app.sh` |

Design and alternatives: [ADR 0008](../docs/decisions/0008-menu-bar-app.md).

## Known limits

- System audio is the whole Mac: a video or a song with words playing during the call ends
  up in the transcript as «Собеседник» too (sounds without speech are skipped).
- All other participants are one channel. The server tells them apart by voice, «Собеседник 1»,
  «Собеседник 2» (ADR 0013), and cuts a phrase where another one takes over (ADR 0014), with
  mistakes: similar voices, and people talking at the same time.
- Text appears about 0.7 s after a phrase ends, up to 3–4 s after a long one: the engine
  transcribes whole phrases (ADR 0006, ADR 0009).
- With `mc-agent` the permissions belong to the terminal app, because a command-line tool has
  no bundle of its own. The menu bar app holds them itself, but it is signed ad hoc, not
  notarized: built on this Mac, for this Mac.
