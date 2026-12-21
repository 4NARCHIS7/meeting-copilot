"""Live sessions: a stream of transcript, summary and status events for the Live screen.

Protocol (docs/live-protocol.md): every session is an append-only log of numbered events,
``segment`` / ``summary`` / ``notice`` / ``status``. The UI reads it over Server-Sent
Events; the event number is the SSE id, so a reconnect resumes exactly where it stopped
(``Last-Event-ID``). Two kinds of producers feed the same log:
* replay: a stored meeting played back in real time or faster;
* the Mac capture agent (``capture``): audio -> speech detection -> speech-to-text, each
  phrase a draft and then its final under one segment id.
The UI cannot tell them apart, so the Live screen needs no changes for the Mac agent.

A rolling summary is refreshed whenever enough new words have arrived and enough time has
passed, in a background thread so the transcript never stalls. The first refresh reads the
transcript so far; each later one reads the previous summary and only the new utterances.
"""

from __future__ import annotations

import bisect
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from meeting_copilot.config import Settings
from meeting_copilot.constants import ID_HEX_CHARS
from meeting_copilot.db import connect, read_snapshot
from meeting_copilot.rag.llm import LLMError, LLMProvider
from meeting_copilot.rag.summary import MeetingSummary, SummaryBudgetError, summarize_segments
from meeting_copilot.transcripts import CHANNEL_LABELS, StoredSegment, load_segments
from meeting_copilot.ui_text import user_message
from meeting_copilot.workspace import SHARED

log = logging.getLogger("meeting_copilot.live")

MAX_SESSIONS = 16  # live sessions kept in memory, ended ones included
SNAPSHOT_NOTICES = 5  # notices a snapshot carries, the latest ones (the screen shows 5)
# A refresh sends the model only what was said since the previous one, plus a few
# utterances before it for context; an hour-long call then costs ~60 small refreshes at
# most instead of ever longer prompts with the whole meeting in each.
ROLLING_MIN_WORDS = 250  # new words before the rolling summary is refreshed
ROLLING_MIN_INTERVAL_S = 60.0  # and at least this much wall time between refreshes
ROLLING_OVERLAP_SEGMENTS = 3  # already summarized utterances sent again before the new ones
MAX_REPLAY_GAP_S = 3.0  # silences in a replay are shortened to at most this
CONTEXT_WINDOW_S = 180.0  # how much of the current meeting goes into a live question
CONTEXT_MAX_CHARS = 1500


@dataclass(frozen=True)
class LiveEvent:
    id: int  # 1-based position in the session log; the SSE event id
    type: str  # segment | summary | notice | status
    data: dict[str, Any]


def _words(seg: StoredSegment) -> int:
    return len(seg.text.split())


def segment_payload(seq: int, seg: StoredSegment) -> dict[str, Any]:
    return {
        "id": seq,  # a later event with the same id replaces this one (partial -> final)
        "channel": seg.channel.value,
        "label": CHANNEL_LABELS[seg.channel],
        "speaker": seg.speaker,
        "t_start": seg.t_start,
        "t_end": seg.t_end,
        "text": seg.text,
        "final": True,
    }


def summary_payload(summary: MeetingSummary) -> dict[str, Any]:
    data = asdict(summary)
    for key in ("decisions", "action_items"):
        for item, obj in zip(data[key], getattr(summary, key), strict=True):
            item["timestamp"] = obj.timestamp
    return data


@dataclass
class LiveSession:
    id: str
    title: str
    source: str  # "replay", or "agent" for the Mac capture agent
    meeting_id: int | None = None
    owner: str = SHARED  # workspace that started it; demo visitors see only their own
    address: str | None = None  # the client's IP, for the demo's per-address limit
    events: list[LiveEvent] = field(default_factory=list)
    segments: list[StoredSegment] = field(default_factory=list)
    summary: MeetingSummary | None = None
    state: str = "live"  # live | ended
    created: float = field(default_factory=time.time)
    _cond: threading.Condition = field(default_factory=threading.Condition, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    # The latest version of every segment id, as published: what a snapshot shows.
    _published: dict[int, dict[str, Any]] = field(default_factory=dict, repr=False)
    _final_by_id: dict[int, StoredSegment] = field(default_factory=dict, repr=False)
    _listeners: list[Callable[[], object]] = field(default_factory=list, repr=False)
    _notices: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=SNAPSHOT_NOTICES), repr=False
    )
    _ended: dict[str, Any] | None = field(default=None, repr=False)  # the "ended" status
    _word_count: int = field(default=0, repr=False)  # words in ``segments``, kept as they change

    def publish(self, type_: str, data: dict[str, Any]) -> LiveEvent:
        with self._cond:
            event = LiveEvent(len(self.events) + 1, type_, data)
            self.events.append(event)
            if type_ == "status" and data.get("state") == "ended":
                self.state = "ended"
                self._ended = data
            elif type_ == "notice":
                self._notices.append(data)
            self._cond.notify_all()
            listeners = list(self._listeners)
        for wake in listeners:
            wake()
        return event

    def subscribe(self, wake: Callable[[], object]) -> Callable[[], None]:
        """Call ``wake`` after every new event, from the thread that published it (it must
        not block). For readers that wait without a thread of their own (the SSE stream).
        Returns the function that unsubscribes."""
        with self._cond:
            self._listeners.append(wake)

        def unsubscribe() -> None:
            with self._cond:
                if wake in self._listeners:
                    self._listeners.remove(wake)

        return unsubscribe

    @property
    def word_count(self) -> int:
        """Words in the meeting's finals so far, without counting them again (AUDIT P7)."""
        return self._word_count

    def add_segment(self, seg: StoredSegment) -> LiveEvent:
        with self._cond:
            self.segments.append(seg)
            self._word_count += _words(seg)
            seq = len(self.segments)
            payload = self._published[seq] = segment_payload(seq, seg)
        return self.publish("segment", payload)

    def publish_segment(self, seq: int, seg: StoredSegment, *, final: bool) -> LiveEvent:
        """A segment under an id the caller chose: a live phrase publishes a draft and then
        its final under one id. Finals join ``segments`` (time order), drafts do not."""
        payload = segment_payload(seq, seg) | {"final": final}
        with self._cond:
            self._drop_final(seq)
            if final:
                self._final_by_id[seq] = seg
                bisect.insort(self.segments, seg, key=lambda s: s.t_start)
                self._word_count += _words(seg)
            self._published[seq] = payload
        return self.publish("segment", payload)

    def withdraw_segment(self, seq: int) -> LiveEvent | None:
        """Take a published segment back (an echo, or a draft whose final came out empty):
        a final with the same id and no text, which the screen drops."""
        with self._cond:
            payload = self._published.get(seq)
            if payload is None:
                return None
            self._drop_final(seq)
            payload = self._published[seq] = payload | {"text": "", "final": True}
        return self.publish("segment", payload)

    def _drop_final(self, seq: int) -> None:
        """Remove the final stored under ``seq``: by identity, as two phrases may be equal."""
        old = self._final_by_id.pop(seq, None)
        if old is not None:
            index = next(i for i, s in enumerate(self.segments) if s is old)
            del self.segments[index]
            self._word_count = max(0, self._word_count - _words(old))

    def end(self, **extra: Any) -> None:
        """The last event. ``extra``: e.g. the meeting a recorded call was saved as."""
        if self.state != "ended":
            self.publish("status", {"state": "ended", **extra})

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def pause(self, seconds: float) -> None:
        """Wait between two replayed segments; returns at once when the session is stopped."""
        self._stop.wait(seconds)

    @property
    def running(self) -> bool:
        """Not ended and not asked to stop: a stopped session only finishes its cleanup."""
        return self.state != "ended" and not self.stopped

    def events_after(self, after: int, timeout: float) -> list[LiveEvent]:
        """Events with id > after; waits up to ``timeout`` for new ones."""
        with self._cond:
            self._cond.wait_for(
                lambda: len(self.events) > after or self.state == "ended", timeout=timeout
            )
            return self.events[after:]

    def snapshot(self) -> tuple[int, dict[str, Any]] | None:
        """The screen as the events so far leave it, and the number of the last of them;
        None before the first event. A tab that opens (or reloads) mid-call gets this one
        event instead of every draft, final and echo taken back since the start."""
        with self._cond:
            if not self.events:
                return None
            visible = [s for s in self._published.values() if not (s["final"] and not s["text"])]
            visible.sort(key=lambda s: (s["t_start"], s["id"]))
            saved_as = self._ended.get("meeting_id") if self._ended else None
            return len(self.events), {
                "state": self.state,
                "title": self.title,
                "source": self.source,
                "meeting_id": saved_as,  # an agent call's saved meeting, as in its "ended"
                "segments": visible,
                "summary": summary_payload(self.summary) if self.summary else None,
                "notices": list(self._notices),
            }

    def context_window(self) -> list[StoredSegment]:
        """The last few minutes of the meeting, for questions asked during it."""
        with self._cond:
            if not self.segments:
                return []
            end = self.segments[-1].t_end
            window = [s for s in self.segments if s.t_end >= end - CONTEXT_WINDOW_S]
        while window and sum(len(s.text) for s in window) > CONTEXT_MAX_CHARS:
            window = window[1:]
        return window

    def info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "source": self.source,
            "meeting_id": self.meeting_id,
            "state": self.state,
            "events": len(self.events),
        }


class LiveError(RuntimeError):
    """No room for another live session. ``per_address``: the client's own limit (try
    later) rather than the server's."""

    def __init__(self, message: str, *, per_address: bool = False) -> None:
        super().__init__(message)
        self.per_address = per_address


class LiveHub:
    """All live sessions of this process, at most MAX_SESSIONS. To make room, ended (then
    stopped) sessions are evicted, oldest first; running ones never are.

    ``one_per_owner``: starting a session stops the owner's previous one (the public demo:
    a visitor cannot keep many replays running at once). ``per_address``: at most this many
    running sessions per client address - a visitor id is free to make up, an address is not.
    """

    def __init__(self, *, one_per_owner: bool = False, per_address: int | None = None) -> None:
        self._sessions: dict[str, LiveSession] = {}
        self._lock = threading.Lock()
        self.one_per_owner = one_per_owner
        self.per_address = per_address

    def create(
        self,
        title: str,
        source: str,
        meeting_id: int | None = None,
        owner: str = SHARED,
        address: str | None = None,
    ) -> LiveSession:
        with self._lock:
            # Everything is checked before anything is stopped: a refused start leaves the
            # owner's running session alone.
            replaced = [
                s
                for s in self._sessions.values()
                if self.one_per_owner and s.owner == owner and s.running
            ]
            running = [s for s in self._sessions.values() if s.running and s not in replaced]
            if (
                self.per_address is not None
                and address is not None
                and sum(s.address == address for s in running) >= self.per_address
            ):
                raise LiveError("Too many live sessions from this address", per_address=True)
            if len(self._sessions) >= MAX_SESSIONS:
                done = [s for s in self._sessions.values() if not s.running or s in replaced]
                if not done:
                    raise LiveError("Too many live sessions running")
                oldest = min(done, key=lambda s: (s.state != "ended", s.created))
                del self._sessions[oldest.id]
            for other in replaced:
                other.stop()
            session = LiveSession(
                uuid.uuid4().hex[:ID_HEX_CHARS], title, source, meeting_id, owner, address=address
            )
            self._sessions[session.id] = session
            return session

    def get(self, session_id: str) -> LiveSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def list(self, owner: str | None = None) -> list[LiveSession]:
        with self._lock:
            sessions = [s for s in self._sessions.values() if owner is None or s.owner == owner]
        return sorted(sessions, key=lambda s: s.created, reverse=True)


class Summarizer(Protocol):
    """What a replay calls: ``RollingSummarizer`` (the model) or the demo's cached one."""

    def maybe_run(self, *, force: bool = False) -> object: ...

    def finish(self, *, final: bool = True, timeout: float = 120.0) -> None: ...


class RollingSummarizer:
    """Refreshes a session's summary in the background when enough new speech arrived."""

    def __init__(
        self,
        session: LiveSession,
        db_path: Path,
        llm_factory: Callable[[], LLMProvider],
        settings: Settings,
    ):
        self.session = session
        self.db_path = db_path
        self.llm_factory = llm_factory
        self.settings = settings
        self.words_at_last = 0
        self.last_run = 0.0
        # The utterances the current summary was made from, by identity (two phrases may
        # be equal; a late final can land anywhere in time order). The objects are kept
        # here so that no new utterance can be given the id of one that is gone.
        self._summarized: dict[int, StoredSegment] = {}
        self._busy = threading.Lock()
        self._thread: threading.Thread | None = None

    def _words(self) -> int:
        return self.session.word_count

    def maybe_run(self, *, force: bool = False) -> threading.Thread | None:
        new_words = self._words() - self.words_at_last
        due = time.monotonic() - self.last_run >= ROLLING_MIN_INTERVAL_S
        if new_words <= 0 or (not force and (new_words < ROLLING_MIN_WORDS or not due)):
            return None
        if not self._busy.acquire(blocking=False):
            return None  # one refresh at a time; the next trigger picks up the rest
        thread = threading.Thread(target=self._run, daemon=True)
        try:
            thread.start()
        except BaseException:  # e.g. no threads left: do not keep the lock forever
            self._busy.release()
            raise
        self._thread = thread
        return thread

    def finish(self, *, final: bool = True, timeout: float = 120.0) -> None:
        """At the end of a meeting: wait for a refresh in flight, then (unless the session
        was stopped) run a final one, so no summary can arrive after the session ended."""
        if self._thread is not None:
            self._thread.join(timeout)
        if not final:
            return
        final_run = self.maybe_run(force=True)
        if final_run is not None:
            final_run.join(timeout)

    def _delta(self, segments: list[StoredSegment]) -> list[StoredSegment] | None:
        """The utterances the current summary has not seen, after up to
        ROLLING_OVERLAP_SEGMENTS that come just before the first of them, in time order;
        None when nothing is new."""
        new = [i for i, s in enumerate(segments) if self._summarized.get(id(s)) is not s]
        if not new:
            return None
        before = range(max(0, new[0] - ROLLING_OVERLAP_SEGMENTS), new[0])
        return [segments[i] for i in (*before, *new)]

    def _run(self) -> None:
        try:
            segments = list(self.session.segments)
            words = sum(map(_words, segments))
            previous = self.session.summary
            delta = None
            if previous is not None:
                delta = self._delta(segments)
                if delta is None:
                    return
            # last_run moves even on failure (no hammering a failing provider), but the
            # word count and what counts as summarized only on success: a failed refresh
            # leaves its utterances "new", so the next or the final refresh sends them.
            self.last_run = time.monotonic()
            conn = connect(self.db_path, check_same_thread=False)
            try:
                summary = summarize_segments(
                    conn,
                    self.llm_factory(),
                    segments,
                    self.settings,
                    title=self.session.title,
                    previous=previous,
                    delta_segments=delta,
                )
            finally:
                conn.close()
            if summary.truncated and previous is not None:
                # The previous summary is the only memory of the start of the call: a cut-off
                # one would lose its items for good. The new utterances stay "new".
                if not previous.truncated:
                    self.session.summary = replace(previous, truncated=True)
                    self.session.publish("summary", summary_payload(self.session.summary))
            elif summary.points:
                if not summary.truncated:  # else the next refresh reads them all again
                    self._summarized = {id(s): s for s in segments}
                    self.words_at_last = words
                self.session.summary = summary
                self.session.publish("summary", summary_payload(summary))
        except (SummaryBudgetError, LLMError) as exc:
            message = f"Саммари не обновилось: {user_message(exc)}"
            self.session.publish("notice", {"level": "warning", "message": message})
        except Exception:  # a summary failure must never kill the live transcript
            log.exception("rolling summary failed")
            self.session.publish("notice", {"level": "warning", "message": "Саммари не обновилось"})
        finally:
            self._busy.release()


def start_replay(
    hub: LiveHub,
    db_path: Path,
    meeting_id: int,
    *,
    speed: float,
    summarizer_factory: Callable[[LiveSession], Summarizer] | None,
    sleep: Callable[[float], None] | None = None,
    owner: str = SHARED,
    workspace: str | None = None,
    address: str | None = None,
) -> LiveSession:
    """Play a stored meeting into a new live session: same events as a real call.
    ``workspace``: the meeting must be in it (KeyError otherwise). ``sleep``: the pause
    between segments; by default one that a stop cuts short. LiveError: no room."""
    conn = connect(db_path)
    try:
        with read_snapshot(conn):
            row = conn.execute(
                "SELECT title, workspace FROM meetings WHERE id = ?", (meeting_id,)
            ).fetchone()
            if row is None or (workspace is not None and row["workspace"] != workspace):
                raise KeyError(meeting_id)
            segments = load_segments(conn, meeting_id)
    finally:
        conn.close()
    session = hub.create(row["title"], "replay", meeting_id, owner, address)
    summarizer = summarizer_factory(session) if summarizer_factory else None
    pause = sleep or session.pause

    def run() -> None:
        try:
            session.publish("status", {"state": "live", "title": session.title, "source": "replay"})
            previous = segments[0].t_start if segments else 0.0
            for seg in segments:
                if session.stopped:
                    break
                pause(min(max(0.0, seg.t_start - previous) / speed, MAX_REPLAY_GAP_S))
                if session.stopped:
                    break
                previous = seg.t_start
                session.add_segment(seg)
                if summarizer:
                    summarizer.maybe_run()
            if summarizer:
                summarizer.finish(final=not session.stopped)
        except Exception:
            log.exception("replay %s failed", session.id)
        finally:
            # Always end: a session left "live" keeps its stream open and its slot taken.
            session.end()

    threading.Thread(target=run, daemon=True, name=f"replay-{session.id}").start()
    return session
