# 0008. The Mac agent as a menu bar app

- Status: accepted; since 2026-12-22 the app also has a window and a Dock icon
- Date: 2026-12-13, updated 2026-12-22

## Context

A call from the Mac took two terminals: `uv run mc serve` in one, `mc-agent` in the other,
and Ctrl+C to end it. macOS granted Microphone and Screen & System Audio Recording to the
terminal app, so any program run from that terminal got them too, and "Allow Terminal to
record the screen" is not something a user expects to read
([#3](https://github.com/4NARCHIS7/meeting-copilot/issues/3), ADR 0006 "Consequences").

Constraints:
- The build needs only the Command Line Tools, as before: no Xcode project.
- No Apple Developer account: no Developer ID signature, no notarization.
- The terminal tool stays, with `--check` and `--test-audio`, and must behave as before.
- One implementation of a call: the echo check, the timeline and the input-switch restart
  (#8) took real calls to get right and must not drift between two copies.

## Decision

**The call moves into a library both front ends use.** `AgentMac` holds what touches the
Mac (ScreenCaptureKit, Core Audio, the WebSocket) and `Call`, one call from the handshake to
the server's "saved". A call reports each step as a `CallEvent` (`AgentCore`, plain values):
`mc-agent` prints them as before, the app feeds them into `MenuModel`, a plain value that
decides the menu's status line, button, symbol and messages. `swift test` covers
`MenuModel`, the channel watch and the wording without a menu bar, a microphone or a
server.

**SwiftUI `MenuBarExtra`, bundled by a script.** SwiftPM builds the `mc-menubar` executable;
`agent/app/make-app.sh` wraps it in `Meeting Copilot.app` with an `Info.plist`
(`LSUIElement`: no Dock icon; `NSMicrophoneUsageDescription`; `NSAllowsLocalNetworking` for
`ws://127.0.0.1`) and signs it ad hoc. The permissions then belong to the app.

**The app starts the server.** If `/healthz` does not answer, the app runs `uv run mc serve`
in the clone it was built from (written into the bundle by the script, `defaults write` to
change), waits until it answers and starts the call. One click from nothing to a recording
call. The server it started stops when it quits; a server started in a terminal is left
alone.

**Stopping in every state.** Before the recording begins the button cancels (the server
drops a call that never started); during it, it ends the call properly; while the server
saves it is disabled. Quitting mid-call ends the call first and waits up to a minute for
the save.

**A window with the web UI (2026-12-22).** The menu alone was enough to record, but the
transcript, the archive and the questions were in a browser tab that the call's app often
covered, and a menu bar item is easy to lose. The app now opens a window: the call's
controls in a bar on top, bound to the same `Recorder` as the menu, and the web UI in a
`WKWebView` under it. So it has a Dock icon and menus (`LSUIElement` is false). The web UI
stays the only one: the window draws no page of its own except "the server is starting" and
"it did not start". It follows the page's theme through one script message, hands links to
other sites to the browser, and does not come to the front when a call begins. Closing it
ends nothing; quitting does.

## Alternatives

- **The app runs `mc-agent` as a child process** and reads its output. The child's
  permissions would still be the app's (macOS attributes them to the responsible app), and
  the terminal tool would stay untouched. But the app would parse text, or a second output
  format would have to be kept in step, and levels a few times a second would go through a
  pipe. One library is less code and the compiler checks the contract.
- **The window's pages in SwiftUI.** A second UI to keep in step with the web one, for the
  same screens.
- **An Xcode project.** Needs Xcode and adds a project file that SwiftPM already replaces.
- **A Developer ID signature and notarization.** Needs a paid account; the app is personal,
  built from the clone on the Mac that runs it.
- **The app embeds the server.** A Python runtime with MLX inside an app bundle is a
  packaging project of its own; starting `uv run mc serve` reuses what is installed.

## Consequences

- A call is one click; no terminal is needed for daily use.
- The ad hoc signature changes with every build and macOS ties the permissions to it, so a
  rebuild may ask for them again. Fine for a personal tool, not for handing the app out.
- macOS gives Screen & System Audio Recording to an app only at its start, so the first
  call needs a restart of the app; the menu offers it.
- The app finds `uv` in the usual places (`~/.local/bin`, Homebrew, `~/.cargo/bin`) or via a
  login shell; an app does not inherit the terminal's PATH.
- The server starts with the window, not with the first call, and runs until the app quits.
- CI builds the bundle, checks its signature and launches it for a few seconds; a call
  itself needs a Mac with a microphone and a person to allow the permissions.
