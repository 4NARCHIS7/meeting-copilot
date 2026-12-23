"""Turning audio tracks into stored meetings: transcribe, normalise terms, save segments."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial

import numpy as np

from meeting_copilot.audio import Channel, Track
from meeting_copilot.constants import SAMPLE_RATE
from meeting_copilot.db import inserted_id
from meeting_copilot.glossary import Glossary
from meeting_copilot.speakers import Heard, SpeakerModel, Voices
from meeting_copilot.stt.base import Segment, STTEngine, is_hallucination
from meeting_copilot.workspace import SHARED, Scope

CHANNEL_LABELS = {Channel.ME: "Я", Channel.THEM: "Собеседник", Channel.MIXED: "Спикер"}


@dataclass(frozen=True)
class StoredSegment:
    channel: Channel
    t_start: float
    t_end: float
    text: str
    text_raw: str
    # Who in the channel: a name, or "1", "2"… for a voice nobody has named (speakers.py).
    # None: not told apart (one person on that side, a phrase too short to tell).
    speaker: str | None = None

    @property
    def label(self) -> str:
        return CHANNEL_LABELS[self.channel]

    @property
    def who(self) -> str:
        """«Собеседник», «Собеседник 2» or «Собеседник (Олег)»."""
        if not self.speaker:
            return self.label
        numbered = self.speaker.isdecimal()
        return f"{self.label} {self.speaker}" if numbered else f"{self.label} ({self.speaker})"


def transcribe_tracks(
    tracks: list[Track],
    engine: STTEngine,
    *,
    language: str,
    glossary: Glossary,
    speakers: SpeakerModel | None = None,
) -> list[StoredSegment]:
    """Transcribe every track and merge the results into one timeline. ``speakers``: also
    tell the voices of a track apart, except the user's own."""
    prompt = glossary.prompt() if engine.supports_prompt else None
    out: list[StoredSegment] = []
    for track in tracks:
        segments = [
            StoredSegment(track.channel, seg.start, seg.end, glossary.apply(seg.text), seg.text)
            for seg in engine.transcribe(track.samples, language=language, prompt=prompt)
        ]
        if speakers is not None and track.channel is not Channel.ME:
            again = partial(engine.transcribe, language=language, prompt=prompt, timestamps=False)
            segments = _tell_apart(segments, track.samples, speakers, again, glossary)
        out += segments
    # Tracks are transcribed one after another; sort so "me" and "them" interleave by time.
    out.sort(key=lambda s: (s.t_start, s.channel.value))
    return out


def _tell_apart(
    segments: list[StoredSegment],
    samples: np.ndarray,
    model: SpeakerModel,
    transcribe: Callable[[np.ndarray], list[Segment]],
    glossary: Glossary,
) -> list[StoredSegment]:
    """The same as a live call does, phrase by phrase (``capture.pipeline``). A segment in
    which another person takes over is cut there, and its parts are transcribed again: the
    engines do not say which word was when."""
    voices = Voices(model)
    out: list[StoredSegment] = []
    for s in segments:
        first = int(s.t_start * SAMPLE_RATE)
        audio = samples[first : int(s.t_end * SAMPLE_RATE)]
        parts: list[tuple[StoredSegment, np.ndarray, Heard | None]] = []
        turns = voices.turns(audio)
        for start, end, heard in turns if len(turns) > 1 else []:
            raw = " ".join(t for seg in transcribe(audio[start:end]) if (t := seg.text.strip()))
            if raw and not is_hallucination(raw):
                t_start, t_end = (first + start) / SAMPLE_RATE, (first + end) / SAMPLE_RATE
                part = StoredSegment(s.channel, t_start, t_end, glossary.apply(raw), raw)
                parts.append((part, audio[start:end], heard))
        for part, its_audio, heard in parts or [(s, audio, None)]:
            voices.add(len(out), its_audio, heard)
            out.append(part)
    labels = voices.labels()
    return [replace(s, speaker=labels[i]) for i, s in enumerate(out)]


def local_now() -> datetime:
    """This machine's clock, with its UTC offset."""
    return datetime.now().astimezone()


def save_meeting(
    conn: sqlite3.Connection,
    *,
    title: str,
    source_name: str | None,
    duration_s: float,
    stt_engine: str,
    language: str,
    segments: list[StoredSegment],
    started_at: str | None = None,
    workspace: str = SHARED,
    source: str = "file",  # or "live": recorded by the Mac agent
) -> int:
    """``started_at``: ISO 8601, a date or a local time with its UTC offset (``local_now``);
    without one, now. The date in it is the meeting's date wherever only a date is shown
    (search, citations, export, issue drafts), so it must be the user's, not UTC's."""
    with conn:  # one transaction: either the whole meeting is stored or nothing
        cur = conn.execute(
            "INSERT INTO meetings (workspace, title, source, source_name, started_at,"
            " duration_s, stt_engine, language) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                workspace,
                title,
                source,
                source_name,
                started_at or local_now().isoformat(timespec="seconds"),
                duration_s,
                stt_engine,
                language,
            ),
        )
        meeting_id = inserted_id(cur)
        conn.executemany(
            "INSERT INTO segments (meeting_id, channel, speaker, t_start, t_end, text, text_raw)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (meeting_id, s.channel.value, s.speaker, s.t_start, s.t_end, s.text, s.text_raw)
                for s in segments
            ],
        )
    return meeting_id


def load_segments(conn: sqlite3.Connection, meeting_id: int) -> list[StoredSegment]:
    rows = conn.execute(
        "SELECT channel, speaker, t_start, t_end, text, text_raw FROM segments"
        " WHERE meeting_id = ? ORDER BY t_start, channel, id",
        (meeting_id,),
    ).fetchall()
    return [
        StoredSegment(
            Channel(r["channel"]), r["t_start"], r["t_end"], r["text"], r["text_raw"], r["speaker"]
        )
        for r in rows
    ]


def rename_speaker(
    conn: sqlite3.Connection,
    meeting_id: int,
    channel: Channel,
    speaker: str | None,
    name: str,
    *,
    workspace: str,
) -> int:
    """Everything ``speaker`` of the channel said gets ``name``; None: nobody was told apart
    there. A name another speaker has makes the two one. In the caller's transaction; returns
    the number of phrases, 0 when the meeting (in this workspace) has no such speaker."""
    return conn.execute(
        "UPDATE segments SET speaker = ? WHERE meeting_id = ? AND channel = ? AND speaker IS ?"
        " AND EXISTS (SELECT 1 FROM meetings WHERE id = ? AND workspace = ?)",
        (name, meeting_id, channel.value, speaker, meeting_id, workspace),
    ).rowcount


def with_speaker_named(text: str, channel: Channel, speaker: str | None, name: str) -> str:
    """A text about the meeting (a summary) after ``rename_speaker``: «Собеседник 2» becomes
    «Олег». In another case than the nominative the name is only added, «Собеседнику 2 (Олег)»:
    nothing here can decline it. A speaker who had a name already is left as written, since
    the text may mean another person of that name."""
    label = CHANNEL_LABELS[channel]
    if speaker is None:
        return re.sub(rf"(?<!\w){label}(?!\w|\s+\d|\s*\()", lambda _: name, text)
    if not speaker.isdecimal():
        return text
    text = re.sub(rf"(?<!\w){label}\s+{speaker}(?!\d)", lambda _: name, text)
    return re.sub(
        rf"(?<!\w){label}(?:а|у|ом|е)\s+{speaker}(?!\d)", lambda m: f"{m[0]} ({name})", text
    )


def meetings_for(conn: sqlite3.Connection, scope: Scope) -> list[sqlite3.Row]:
    """The meetings ``scope`` sees, newest first, with their number of segments and whether
    a summary is stored (``segments``, ``has_summary``)."""
    where, params = scope.where("m.workspace")
    return conn.execute(
        "SELECT m.id, m.workspace, m.title, m.started_at, m.duration_s,"  # noqa: S608
        " m.source_name, m.stt_engine,"
        " (SELECT COUNT(*) FROM segments s WHERE s.meeting_id = m.id) AS segments,"
        " EXISTS (SELECT 1 FROM meeting_summaries x"
        f" WHERE x.meeting_id = m.id) AS has_summary FROM meetings m WHERE {where}"
        " ORDER BY m.started_at DESC, m.id DESC",
        params,
    ).fetchall()


VOICE_CELLS = 80  # how finely a meeting card draws who spoke when
_VOICES = {frozenset(): ".", frozenset({"me"}): "m", frozenset({"them"}): "t"}


def voice_cells(
    spans: Iterable[tuple[str, float, float]], duration_s: float, cells: int = VOICE_CELLS
) -> str:
    """Who spoke when, as ``cells`` characters over the whole meeting: ``m`` me, ``t`` them,
    ``b`` both, ``x`` a one-track recording, ``.`` nobody. A channel takes the cells whose
    middle falls inside its phrase, and always the cell of the phrase's own middle, so a
    short "yes" in a long call stays visible."""
    if duration_s <= 0:
        return ""
    who: list[set[str]] = [set() for _ in range(cells)]
    scale = cells / duration_s
    for channel, start, end in spans:
        first, last = math.ceil(start * scale - 0.5), math.ceil(end * scale - 0.5)
        middle = int((start + end) / 2 * scale)
        for i in {middle, *range(first, last)}:
            who[min(max(i, 0), cells - 1)].add(channel)
    return "".join("x" if "mixed" in w else _VOICES.get(frozenset(w), "b") for w in who)


def meeting_cards(conn: sqlite3.Connection, scope: Scope) -> dict[int, tuple[str | None, str]]:
    """What the archive draws for each meeting ``scope`` sees: the first point of its summary
    (None without one) and ``voice_cells``."""
    where, params = scope.where("m.workspace")
    spans: dict[int, list[tuple[str, float, float]]] = {}
    for row in conn.execute(
        "SELECT s.meeting_id, s.channel, s.t_start, s.t_end FROM segments s"  # noqa: S608
        f" JOIN meetings m ON m.id = s.meeting_id WHERE {where}",
        params,
    ):
        spans.setdefault(row[0], []).append((row[1], row[2], row[3]))
    cards = {}
    for row in conn.execute(
        "SELECT m.id, m.duration_s, (SELECT json_extract(x.content, '$.points[0]')"  # noqa: S608
        f" FROM meeting_summaries x WHERE x.meeting_id = m.id) FROM meetings m WHERE {where}",
        params,
    ):
        of_meeting = spans.get(row[0], [])
        duration = row[1] or max((end for _, _, end in of_meeting), default=0.0)
        cards[row[0]] = (row[2], voice_cells(of_meeting, duration))
    return cards


def meeting_count(conn: sqlite3.Connection, workspace: str) -> int:
    query = "SELECT COUNT(*) FROM meetings WHERE workspace = ?"
    return conn.execute(query, (workspace,)).fetchone()[0]


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ------------------------------------------------------------------ text transcript import

_LABEL_TO_CHANNEL = {label.lower(): channel for channel, label in CHANNEL_LABELS.items()}
_LINE = re.compile(
    r"^\[(?:(\d+):)?(\d{1,2}):(\d{2})\]\s*"  # [0:12:30]
    r"([^:(]+?)(?:\s+(\d{1,3}))?\s*(?:\(([^)]*)\))?\s*:\s*(.*)$"  # Собеседник 2 (Олег): text
)
_DATE = re.compile(r"^date:\s*(\d{4}-\d{2}-\d{2})\s*$", re.IGNORECASE)
LAST_SEGMENT_S = 5.0


@dataclass(frozen=True)
class ParsedTranscript:
    title: str
    date: str | None
    segments: list[StoredSegment]


def parse_transcript(text: str, *, default_title: str) -> ParsedTranscript:
    """Parse a plain-text transcript, one utterance per line::

        # Планёрка мобильной команды
        date: 2026-11-10

        [00:05] Я: Всем привет.
        [00:12] Собеседник (Олег): Привет! По релизу...
        [00:20] Собеседник 2: И по тестам...

    Labels are Я / Собеседник / Спикер, then an optional name in brackets, or a number for
    one of several people without a name. A line without
    a timestamp continues the previous utterance. Each utterance ends where the next begins.
    """
    title, date = default_title, None
    rows: list[tuple[float, Channel, str | None, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# ") and not rows:
            title = line[2:].strip()
            continue
        if (m := _DATE.match(line)) and not rows:
            date = m.group(1)
            continue
        m = _LINE.match(line)
        if m:
            h, mm, ss, label, number, name, body = m.groups()
            channel = _LABEL_TO_CHANNEL.get(label.strip().lower())
            if channel is None:
                raise ValueError(f"Unknown speaker label {label!r} in line: {line!r}")
            seconds = int(h or 0) * 3600 + int(mm) * 60 + int(ss)
            speaker = (name or "").strip() or number
            rows.append((float(seconds), channel, speaker, body.strip()))
        elif rows:
            t, channel, name, body = rows[-1]
            rows[-1] = (t, channel, name, f"{body} {line}")
        else:
            raise ValueError(f"Text before the first timestamped line: {line!r}")
    segments = []
    for i, (t, channel, name, body) in enumerate(rows):
        end = rows[i + 1][0] if i + 1 < len(rows) else t + LAST_SEGMENT_S
        segments.append(StoredSegment(channel, t, max(t, end), body, body, name))
    return ParsedTranscript(title, date, segments)


def format_transcript(title: str, segments: list[StoredSegment], *, date: str | None = None) -> str:
    """The text format ``parse_transcript`` reads: ``mc import-transcript`` takes it back.
    Times are rounded down to the second; each utterance ends where the next begins."""
    lines = [f"# {title}"]
    if date:
        lines.append(f"date: {date}")
    lines.append("")
    for s in segments:
        text = " ".join(s.text.split())  # one line each: a newline would start a new one
        lines.append(f"[{format_timestamp(s.t_start)}] {s.who}: {text}")
    return "\n".join(lines) + "\n"
