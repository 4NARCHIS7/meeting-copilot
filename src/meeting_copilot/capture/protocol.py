"""The Mac agent's WebSocket protocol (docs/live-protocol.md, "The Mac agent's WebSocket").

Text messages are JSON objects with a ``type``; binary messages are audio frames:
one byte of channel code, then 16 kHz mono PCM, signed 16-bit little-endian.

    agent  -> server  {"type": "start", "title": "...", "channels": ["me", "them"],
                       "summarize": true, "protocol": 1}
    server -> agent   {"type": "started", "session": "<id>", "vad": "...", "stt": "..."}
    agent  -> server  <frame> <frame> ...       (any channel, any order, each in time order)
    agent  -> server  {"type": "stop"}
    server -> agent   {"type": "saved", "meeting_id": 7, "segments": 42, "stats": {...}}

Any problem: ``{"type": "error", "message": "..."}`` and the server closes the socket.
"""

from __future__ import annotations

from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from meeting_copilot.audio import Channel
from meeting_copilot.constants import MAX_TITLE_CHARS, MIB, SAMPLE_RATE

PROTOCOL: Final = 1
AGENT_PATH = "/api/live/agent"
AGENT_CLIENT = "agent"  # the X-MC-Client header of the native agent
CHANNEL_CODES: dict[int, Channel] = {0: Channel.ME, 1: Channel.THEM, 2: Channel.MIXED}
CODE_OF: dict[Channel, int] = {ch: code for code, ch in CHANNEL_CODES.items()}
MAX_FRAME_SAMPLES = SAMPLE_RATE  # at most one second of audio per frame
MAX_FRAME_BYTES = 1 + 2 * MAX_FRAME_SAMPLES
MAX_MESSAGE_BYTES = MIB  # uvicorn drops anything larger before it reaches the app


class ProtocolError(ValueError):
    """The agent sent something the protocol does not allow; the message says what."""


class StartMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["start"]
    protocol: Literal[1] = PROTOCOL
    title: str = Field(default="", max_length=MAX_TITLE_CHARS)
    channels: list[Literal["me", "them", "mixed"]] = Field(min_length=1, max_length=3)
    summarize: bool = True

    @field_validator("channels")
    @classmethod
    def _distinct(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("channels must not repeat")
        return value

    def channel_list(self) -> list[Channel]:
        return [Channel(c) for c in self.channels]


def encode_frame(channel: Channel, samples: np.ndarray) -> bytes:
    """Float samples in [-1, 1] (or int16 PCM) as one binary frame."""
    if samples.dtype != np.int16:
        samples = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    return bytes([CODE_OF[channel]]) + samples.astype("<i2", copy=False).tobytes()


def decode_frame(data: bytes) -> tuple[Channel, np.ndarray]:
    """One binary frame -> its channel and float32 samples in [-1, 1)."""
    if len(data) < 3 or len(data) > MAX_FRAME_BYTES or (len(data) - 1) % 2:
        raise ProtocolError(
            f"an audio frame is 1 byte of channel and 1..{MAX_FRAME_SAMPLES} 16-bit samples"
        )
    channel = CHANNEL_CODES.get(data[0])
    if channel is None:
        raise ProtocolError(f"unknown channel code {data[0]}")
    pcm = np.frombuffer(data, dtype="<i2", offset=1)
    return channel, pcm.astype(np.float32) / 32768.0
