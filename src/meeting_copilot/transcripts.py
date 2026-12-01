"""Turning audio tracks into stored meetings: transcribe, normalise terms, save segments."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from meeting_copilot.audio import Channel, Track
from meeting_copilot.glossary import Glossary
from meeting_copilot.stt.base import STTEngine

CHANNEL_LABELS = {Channel.ME: "Я", Channel.THEM: "Собеседник", Channel.MIXED: "Спикер"}


@dataclass(frozen=True)
class StoredSegment:
    channel: Channel
    t_start: float
    t_end: float
    text: str
    text_raw: str

    @property
    def label(self) -> str:
        return CHANNEL_LABELS[self.channel]


def transcribe_tracks(
    tracks: list[Track], engine: STTEngine, *, language: str, glossary: Glossary
) -> list[StoredSegment]:
    """Transcribe every track and merge the results into one timeline."""
    prompt = glossary.prompt() if engine.supports_prompt else None
    out: list[StoredSegment] = []
    for track in tracks:
        for seg in engine.transcribe(track.samples, language=language, prompt=prompt):
            out.append(
                StoredSegment(track.channel, seg.start, seg.end, glossary.apply(seg.text), seg.text)
            )
    # Tracks are transcribed one after another; sort so "me" and "them" interleave by time.
    out.sort(key=lambda s: (s.t_start, s.channel.value))
    return out


def save_meeting(
    conn: sqlite3.Connection,
    *,
    title: str,
    source_name: str | None,
    duration_s: float,
    stt_engine: str,
    language: str,
    segments: list[StoredSegment],
) -> int:
    with conn:  # one transaction: either the whole meeting is stored or nothing
        cur = conn.execute(
            "INSERT INTO meetings (title, source, source_name, started_at, duration_s,"
            " stt_engine, language) VALUES (?, 'file', ?, ?, ?, ?, ?)",
            (
                title,
                source_name,
                datetime.now(UTC).isoformat(timespec="seconds"),
                duration_s,
                stt_engine,
                language,
            ),
        )
        meeting_id = int(cur.lastrowid)
        conn.executemany(
            "INSERT INTO segments (meeting_id, channel, t_start, t_end, text, text_raw)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [
                (meeting_id, s.channel.value, s.t_start, s.t_end, s.text, s.text_raw)
                for s in segments
            ],
        )
    return meeting_id


def load_segments(conn: sqlite3.Connection, meeting_id: int) -> list[StoredSegment]:
    rows = conn.execute(
        "SELECT channel, t_start, t_end, text, text_raw FROM segments"
        " WHERE meeting_id = ? ORDER BY t_start, channel",
        (meeting_id,),
    ).fetchall()
    return [
        StoredSegment(Channel(r["channel"]), r["t_start"], r["t_end"], r["text"], r["text_raw"])
        for r in rows
    ]


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
