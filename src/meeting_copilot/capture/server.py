"""One call recorded by the Mac agent, on the server side.

The WebSocket handler (``api.py``) owns the connection; this owns the call: a live session
with source "agent", the ``LiveCapture`` that turns frames into segments, the rolling
summary, and at the end the meeting saved as text (source "live") with its search index
and its last summary. Blocking work only: the handler runs it in worker threads.

The agent sends audio in real time, so the server must take it in at that pace too. How far
its intake fell behind is measured here: the latency of a phrase is counted from the moment
its audio was taken in, and would not show a backlog of audio still waiting to be read.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from meeting_copilot.audio import Channel
from meeting_copilot.capture.health import MicWatch
from meeting_copilot.capture.pipeline import LiveCapture
from meeting_copilot.capture.protocol import StartMessage
from meeting_copilot.capture.vad import SAMPLE_RATE, VADModel
from meeting_copilot.config import Settings
from meeting_copilot.db import connect
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.store import reindex_meeting
from meeting_copilot.live import LiveHub, RollingSummarizer
from meeting_copilot.rag.llm import LLMProvider
from meeting_copilot.rag.summary import store_summary
from meeting_copilot.stt.base import STTEngine
from meeting_copilot.transcripts import StoredSegment, format_transcript, save_meeting
from meeting_copilot.workspace import LOCAL

log = logging.getLogger("meeting_copilot.capture")

MAX_CALL_S = 4 * 3600  # a call longer than this is ended and saved
UNSAVED_DIR = "unsaved"  # under the data directory: calls the database did not take


def default_title(now: datetime | None = None) -> str:
    return f"Звонок {(now or datetime.now().astimezone()):%d.%m.%Y %H:%M}"  # the Mac's clock


class AgentCall:
    def __init__(
        self,
        hub: LiveHub,
        start: StartMessage,
        *,
        engine: STTEngine,
        vad: VADModel,
        glossary: Glossary | Callable[[], Glossary],
        settings: Settings,
        llm_factory: Callable[[], LLMProvider] | None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """``llm_factory``: None for no rolling summary. LiveError: no room for a session."""
        self.settings = settings
        self.clock = clock
        self._began: float | None = None  # when the audio's first sample was spoken
        self._behind_max = 0.0  # seconds the intake fell behind real time, at most
        self.save_problem: str | None = None  # set by finish() when the database refused
        self.engine = engine
        self.vad_name = vad.name
        self.session = hub.create(start.title.strip() or default_title(), "agent", owner=LOCAL.own)
        try:
            self.summarizer = (
                RollingSummarizer(self.session, settings.db_path, llm_factory, settings)
                if llm_factory is not None and start.summarize
                else None
            )
            self.capture = LiveCapture(
                self.session,
                engine,
                vad,
                channels=start.channel_list(),
                language=settings.stt_language,
                glossary=glossary,
                on_final=self.summarizer.maybe_run if self.summarizer else None,
            )
            self.mic_watch = MicWatch(start.channel_list())
        except BaseException:  # a session without a producer would hold its slot forever
            self.session.end()
            raise
        self.session.publish(
            "status", {"state": "live", "title": self.session.title, "source": "agent"}
        )

    @property
    def too_long(self) -> bool:
        return self.capture.duration_s > MAX_CALL_S

    def feed(self, channel: Channel, samples: np.ndarray) -> None:
        now = self.clock()
        self.capture.feed(channel, samples)
        if self._began is None:  # the first frame: on time by definition
            self._began = now - len(samples) / SAMPLE_RATE
        self._behind_max = max(self._behind_max, self._behind(now))
        notice = self.mic_watch.feed(channel, samples)
        if notice is not None:  # the user's side is being lost, or is back
            self.session.publish("notice", {"level": "warning", "message": notice})

    def _behind(self, now: float) -> float:
        """Seconds between real time and the audio taken in so far (0 before the first
        frame; below 0 when the audio comes faster, as from ``mc live-feed --fast``)."""
        if self._began is None:
            return 0.0
        return now - self._began - self.capture.duration_s

    def finish(self, db_path: Path, embedder: Callable[[], Embedder]) -> dict[str, Any]:
        """The last phrases, the final summary, then the meeting is saved and the session
        ends. Returns the agent's "saved" message. Nothing here may be skipped: it also
        runs when the agent vanished mid-call.

        If the database refuses the meeting, the transcript goes to a text file under
        ``data/unsaved`` instead, ``save_problem`` says where (for the agent's "error")
        and the Live screen gets the same notice."""
        meeting_id = None
        segments: list[StoredSegment] = []
        stopped = self.clock()
        behind_at_stop = self._behind(stopped)
        try:
            segments = self.capture.finish()
            transcribed = self.clock()
            if self.summarizer is not None:
                self.summarizer.finish(final=True)
            summarized = self.clock()
            if segments:
                try:
                    meeting_id = self._save(db_path, embedder, segments)
                except Exception:
                    log.exception("saving the live call failed")
                    self.save_problem = self._keep_unsaved(segments)
                    self.session.publish("notice", {"level": "error", "message": self.save_problem})
            timing = {
                "intake_behind_max_s": round(max(0.0, self._behind_max), 2),
                "intake_behind_at_stop_s": round(max(0.0, behind_at_stop), 2),
                "last_phrases_s": round(transcribed - stopped, 2),
                "summary_s": round(summarized - transcribed, 2),
                "save_s": round(self.clock() - summarized, 2),
            }
            log.info("call %s ended: %s", self.session.id, timing)
            return {
                "type": "saved",
                "session": self.session.id,
                "meeting_id": meeting_id,
                "segments": len(segments),
                "duration_s": round(self.capture.duration_s, 1),
                "stats": self.capture.stats.summary(),
                "timing": timing,
            }
        finally:
            # The Live screen links to the saved meeting.
            self.session.end(**({"meeting_id": meeting_id} if meeting_id else {}))

    def _save(
        self, db_path: Path, embedder: Callable[[], Embedder], segments: list[StoredSegment]
    ) -> int:
        conn = connect(db_path, check_same_thread=False)
        try:
            meeting_id = save_meeting(
                conn,
                title=self.session.title,
                source_name=None,
                duration_s=round(self.capture.duration_s, 3),
                stt_engine=self.engine.name,
                language=self.settings.stt_language,
                segments=segments,
                workspace=LOCAL.own,
                source="live",
            )
            summary = self.session.summary
            if summary is not None and summary.points:
                store_summary(conn, meeting_id, summary, workspace=LOCAL.own)
            self.session.meeting_id = meeting_id
            try:
                reindex_meeting(conn, embedder(), meeting_id)
            except Exception:  # the transcript is saved; search can be rebuilt
                log.exception("indexing the live meeting failed")
                self.session.publish(
                    "notice",
                    {
                        "level": "warning",
                        "message": "Встреча сохранена, но не проиндексирована:"
                        " нажмите «Переиндексировать» на её странице",
                    },
                )
            return meeting_id
        finally:
            conn.close()

    def _keep_unsaved(self, segments: list[StoredSegment]) -> str:
        """The transcript as a file ``mc import-transcript`` reads. Returns what to tell."""
        now = datetime.now().astimezone()
        folder = self.settings.data_dir / UNSAVED_DIR
        path = folder / f"{now:%Y%m%d-%H%M%S}-{self.session.id}.md"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(
                format_transcript(self.session.title, segments, date=f"{now:%Y-%m-%d}"),
                encoding="utf-8",
            )
        except OSError:
            log.exception("keeping the unsaved call in %s failed", folder)
            return "Звонок не сохранился: база данных и диск недоступны, текст потерян"
        return (
            f"Звонок не сохранился в архив, текст записан в {path}. "
            f"Добавить его в архив: uv run mc import-transcript {path}"
        )
