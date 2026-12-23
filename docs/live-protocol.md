# Live protocol

How the Live screen (the «Звонок» tab) receives a meeting while it happens. One protocol for every source:
the replay of a stored meeting and a call recorded by the Mac capture agent (`agent/`).
The UI cannot tell them apart.

## Sessions

| Request | Purpose |
|---|---|
| `POST /api/live/replay` `{"meeting_id": 2, "speed": 5, "summarize": true}` | Start a replay; returns `{"session": {"id", "title", "state", ...}}` |
| `GET /api/live` | Sessions of this server process, newest first (`source`: `replay` / `agent`) |
| `POST /api/live/{id}/stop` | Stop a session (it then ends) |
| `GET /api/live/{id}/events` | The event stream (Server-Sent Events); `?snapshot=1` starts it with the screen so far |
| `POST /api/ask` `{"question": "...", "live_session_id": "<id>"}` | A question that may cite the last minutes of this meeting |

Write requests need the `X-MC-Client: web` header (see `api/app.py`).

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
| `status` | `{"state": "live", "title", "source"}` / `{"state": "ended"}` | First and last event of a session. An agent call's `ended` carries `meeting_id`, the meeting it was saved as |
| `segment` | see above | One utterance. `id` is the utterance number within the session; a later `segment` with the same `id` replaces the earlier one (`final: false` -> `true`). A `final` with an empty `text` takes the utterance back (an echo, or a draft that came out empty): the screen drops the line |
| `summary` | `{"points": [...], "decisions": [...], "action_items": [...], "dropped", "truncated", "read_from", "provider", "model", "usage"}` | Rolling summary; each decision / item has `text`, `quote`, `t_start`, `timestamp` (`owner`, `due` for items). `truncated`: an answer hit the length limit, items may be missing. `read_from`: seconds; the transcript before it did not fit into the prompt and is not in the summary (else `null`) |
| `notice` | `{"level": "warning" or "error", "message"}` | Something the user should know (summary failed, budget reached, a phrase that could not be recognised; in a call from the Mac agent, a microphone that has sent nothing or only zeros for 10 s, and its return). `error`: the call could not be saved, and the message names the file its text went to |

**Snapshot.** A tab that opens (or reloads) an hour into a call would replay thousands of
events, old drafts and echoes taken back included. With `?snapshot=1`, a first connection
(no `Last-Event-ID`) starts with one `snapshot` event instead: the screen as all events so
far leave it, with the `id` of the last of them, so the stream and any reconnect go on
from there. A reconnect sends `Last-Event-ID` and never gets a second snapshot. Without the
parameter the stream is the whole log, as before. A session with no events yet sends no
snapshot. After an ended session's snapshot the stream closes.

```
id: 2513
event: snapshot
data: {"state": "live", "title": "…", "source": "agent", "meeting_id": null,
       "segments": [{"id": 1, …}, …], "summary": {…} or null, "notices": [{…}, …]}
```

`segments`: the latest version of each utterance, in time order (`t_start`, then `id`),
drafts included and utterances taken back left out. `summary`: as in a `summary` event, or
`null`. `notices`: the last five. `meeting_id`: what an agent call's `ended` carries (the
meeting it was saved as), else `null`.

`channel` is `me` (microphone), `them` (system audio) or `mixed` (one-track recording).
`speaker` is who speaks in the channel: a name, or `"1"`, `"2"`… for voices told apart and not
named (ADR 0013), else `null`. In a call it may become known only later: the `segment` is then
sent again, final, with the same `id` and text and another `speaker`. When two people share a
phrase (ADR 0014), the final under the drafts' `id` has the words of the first one only, and
the others' words follow as finals with new `id`s.

## The Mac agent's WebSocket

`ws://127.0.0.1:8765/api/live/agent`, local mode only (ADR 0006). The agent (`agent/`) and
`mc live-feed` speak it; it is not for browsers.

**Who may connect.** In demo mode the route does not exist and the server speaks no
WebSocket at all (an upgrade is answered `404`). In local mode the handshake is refused
with `403` unless all of these hold, and with `409` while another call is recorded:
- the `Host` header is a loopback name (DNS rebinding);
- the client address is loopback;
- there is **no `Origin` header**: every browser sends one on a WebSocket, a native
  client does not, so no web page can open this socket, not even one served by us;
- `X-MC-Client: agent`, a header a browser cannot set on a WebSocket.

**Messages.** Text messages are JSON with a `type`; binary messages are audio.

| Direction | Message | Meaning |
|---|---|---|
| agent -> | `{"type": "start", "protocol": 1, "title": "", "channels": ["me", "them"], "summarize": true}` | First message, within 10 s. `channels`: `me`, `them`, `mixed`, each at most once. An empty title becomes "Звонок <date time>" |
| -> agent | `{"type": "started", "session": "<id>", "vad": "silero-v6.3", "stt": "gigaam"}` | The models are loaded and the live session exists (the Live screen opens it by itself) |
| agent -> | binary frame | One byte of channel code (`0` me, `1` them, `2` mixed), then 16 kHz mono PCM, signed 16-bit little-endian: 1 to 16000 samples. The agent sends 100 ms frames, each channel in time order |
| agent -> | `{"type": "stop"}` | End of the call |
| -> agent | `{"type": "saved", "session", "meeting_id", "segments", "duration_s", "stats", "timing"}` | The call is saved (`meeting_id` is `null` when nothing was said). `stats`: `drafts`, `finals`, `echoes_dropped`, `failures`, `finals_ready_early`, `engine_passes`, `engine_busy_s`, `speakers` (voices told apart on the other side, 0 or 1 when nobody had to be), `speaker_turns` (times a phrase was cut because another person took over), `speakers_busy_s`, `latency_p50_s`, `latency_p95_s`, `latency_max_s` (from the moment the end of the speech was taken in), `engine_wait_p95_s`, `engine_wait_max_s` (how long a final or settled draft that needed the speech engine waited for it: a draft or the other channel's phrase was on it). `timing`: `intake_behind_max_s` and `intake_behind_at_stop_s`, how far the server's intake of audio fell behind real time (meaningful only for audio sent in real time), and `last_phrases_s`, `save_s`, `summary_s`, the steps after the stop, in this order |
| -> agent | `{"type": "error", "message"}` | Something was wrong (a bad message or frame, the speech model could not be loaded). The server then closes the socket; a call already started is still saved first. Also sent just before `saved` when the database refused the call: its text is then in `data/unsaved/<time>-<session>.md`, which `mc import-transcript` adds to the archive, and `meeting_id` is `null` |

The call also ends, and is saved, when the agent disconnects, when someone presses Stop on
the Live screen (the next frame finds out) and after 4 hours.

After the stop the last phrases are transcribed, then the meeting is saved and indexed with
the summary the call has so far, and only then the final summary is asked for: it may wait
minutes for the model, and a server that dies meanwhile must not take the transcript with it.
The meeting's date (`started_at`) is when the call began, in the Mac's time with its offset.

**On the server.** Each channel is cut into phrases by Silero VAD (32 ms windows): a phrase
ends after 0.6 s of silence; past 10 s, at its first pause over 0.2 s; at 15 s, in the
quietest moment of its last 3 s (with none, at the next gap between words, 18 s at most). Every 2 s of a phrase a draft is transcribed
(`final: false`), then the whole phrase (`final: true`, same `id`). The engine runs without word timestamps for live phrases, finals before drafts,
and a waiting draft is replaced by a newer one. A `me` phrase that overlaps a `them`
phrase and says nearly the same words is an echo of the loudspeakers and is dropped (or
taken back). The voices of a `them` channel are told apart, phrase by phrase (ADR 0013), and a
phrase is cut where another person takes over (ADR 0014).
Only text is kept: the audio of a phrase is gone once it is transcribed.

**Without the agent.** `mc live-feed call.m4a --split-stereo` plays a recording into the
running server exactly like the agent would (100 ms frames at the recording's pace,
`--speed`, `--fast`) and prints the latency, the speech engine's passes and busy time,
the steps after the stop and, at the recording's pace, how far the server's intake fell
behind real time: the latency counts from the moment audio was taken in, so a backlog of
audio waiting to be read would not show in it. With `--reference` it also prints the word
error rate.
