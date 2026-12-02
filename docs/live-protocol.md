# Live protocol

How the Live screen receives a meeting while it happens. One protocol for every source:
the replay of a stored meeting (today) and the Mac capture agent (next stage). The UI
cannot tell them apart.

## Sessions

| Request | Purpose |
|---|---|
| `POST /api/live/replay` `{"meeting_id": 2, "speed": 5, "summarize": true}` | Start a replay; returns `{"session": {"id", "title", "state", ...}}` |
| `GET /api/live` | Sessions of this server process, newest first |
| `POST /api/live/{id}/stop` | Stop a session (it then ends) |
| `GET /api/live/{id}/events` | The event stream (Server-Sent Events) |
| `POST /api/ask` `{"question": "...", "live_session_id": "<id>"}` | A question that may cite the last minutes of this meeting |

Write requests need the `X-MC-Client: web` header (see `api.py`).

## Event stream

Each session is an append-only log; events are numbered from 1 and the number is the SSE
`id`. A client that reconnects sends `Last-Event-ID` (EventSource does this by itself) and
receives only what came after. Once a session has ended and everything was delivered, the
endpoint answers `204 No Content`, which tells EventSource to stop reconnecting.
A `: keep-alive` comment is sent every 15 s of silence.

```
id: 7
event: segment
data: {"id": 5, "channel": "them", "label": "Собеседник", "speaker": "Олег",
       "t_start": 41.0, "t_end": 47.0, "text": "…", "final": true}
```

| Event | Data | Meaning |
|---|---|---|
| `status` | `{"state": "live", "title", "source"}` / `{"state": "ended"}` | First and last event of a session |
| `segment` | see above | One utterance. `id` is the utterance number within the session; a later `segment` with the same `id` replaces the earlier one (`final: false` -> `true`) |
| `summary` | `{"points": [...], "decisions": [...], "action_items": [...], "dropped", "provider", "model", "usage"}` | Rolling summary; each decision / item has `text`, `quote`, `t_start`, `timestamp` (`owner`, `due` for items) |
| `notice` | `{"level": "warning", "message"}` | Something the user should know (summary failed, budget reached) |

`channel` is `me` (microphone), `them` (system audio) or `mixed` (one-track recording).
`speaker` is a name inside the channel when known (diarization, later), else `null`.

## For the Mac agent (next stage)

The agent will create a session with `source: "agent"` and send 16 kHz mono PCM per channel
over a WebSocket. The server cuts phrases with VAD, transcribes them with Whisper and
publishes `segment` events: `final: false` while a phrase is being recognised and
`final: true` with the same `id` when it is done. Nothing in this document or in the UI
changes for that.
