"""A recording played into the agent endpoint as if it were a live call.

``mc live-feed`` uses it to test the whole live path (VAD, phrases, Whisper, the Live
screen, saving) without the Mac agent and without a microphone: frames go out at the
pace of the recording (or faster), exactly as the agent would send them.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, Protocol

from meeting_copilot.audio import Track
from meeting_copilot.capture.protocol import PROTOCOL, encode_frame
from meeting_copilot.capture.vad import SAMPLE_RATE

FRAME_S = 0.1  # the agent sends 100 ms frames too


class FeedError(RuntimeError):
    """The server refused the call or broke it off; the message is the server's."""


class Link(Protocol):
    """One WebSocket connection: the websockets client, or Starlette's test client."""

    def send(self, message: bytes | str) -> None: ...

    def recv(self) -> str: ...


def _expect(link: Link, wanted: str) -> dict[str, Any]:
    message = json.loads(link.recv())
    if message.get("type") == "error":
        raise FeedError(message.get("message", "error"))
    if message.get("type") != wanted:
        raise FeedError(f"expected {wanted!r} from the server, got {message.get('type')!r}")
    return message


def feed_tracks(
    link: Link,
    tracks: list[Track],
    *,
    title: str = "",
    summarize: bool = True,
    speed: float | None = 1.0,
    on_started: Callable[[dict[str, Any]], object] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Start a call, send every track in 100 ms frames, stop, and return the server's
    "saved" message. ``speed``: 1.0 is real time, None is as fast as possible."""
    channels = [t.channel.value for t in tracks]
    link.send(
        json.dumps(
            {
                "type": "start",
                "protocol": PROTOCOL,
                "title": title,
                "channels": channels,
                "summarize": summarize,
            }
        )
    )
    started = _expect(link, "started")
    if on_started is not None:
        on_started(started)
    step = int(FRAME_S * SAMPLE_RATE)
    longest = max((len(t.samples) for t in tracks), default=0)
    began = clock()
    for n, offset in enumerate(range(0, longest, step), start=1):
        for track in tracks:
            frame = track.samples[offset : offset + step]
            if len(frame):
                link.send(encode_frame(track.channel, frame))
        if speed:
            sleep(max(0.0, began + n * FRAME_S / speed - clock()))
    link.send(json.dumps({"type": "stop"}))
    return _expect(link, "saved")
