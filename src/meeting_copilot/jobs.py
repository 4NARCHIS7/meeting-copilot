"""Background jobs (audio transcription): one worker thread, jobs run one at a time.

Transcribing an hour of audio takes minutes and needs the whole GPU, so uploads are queued
and the UI polls the job. Uploaded audio is deleted as soon as the job ends: only the
transcript is kept.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from meeting_copilot.constants import ID_HEX_CHARS

log = logging.getLogger("meeting_copilot.jobs")

MAX_KEPT_JOBS = 50
UPLOADS_DIR = "uploads"  # under the data directory: audio waiting for its job


def remove_orphan_uploads(data_dir: Path) -> int:
    """At server start: jobs live in memory, so any audio left in ``uploads`` belongs to a
    job a crash or a kill took away. It will never be transcribed; audio is not kept.
    Returns how many files were removed."""
    removed = 0
    folder = data_dir / UPLOADS_DIR
    if not folder.is_dir():
        return 0
    for path in folder.iterdir():
        if path.is_file():
            try:
                path.unlink()
                removed += 1
            except OSError:
                log.exception("could not remove the leftover upload %s", path)
    if removed:
        log.warning("removed %d audio file(s) left by jobs that did not finish", removed)
    return removed


@dataclass
class Job:
    id: str
    kind: str
    title: str
    owner: str = "shared"  # workspace that submitted it; demo visitors see only their own
    state: str = "queued"  # queued | running | done | error
    message: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)

    def info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "state": self.state,
            "message": self.message,
            "result": self.result,
        }


def _short(exc: Exception) -> str:
    return str(exc) if isinstance(exc, ValueError | RuntimeError) else "Ошибка"


class JobQueue:
    """``describe`` words a failed job's exception for the user (the API passes
    ``ui_text.user_message``); the traceback goes to the log either way."""

    def __init__(self, describe: Callable[[Exception], str] = _short) -> None:
        self._describe = describe
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[tuple[Job, Callable[[Job], dict[str, Any]]]] = queue.Queue()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def submit(
        self, kind: str, title: str, work: Callable[[Job], dict[str, Any]], owner: str = "shared"
    ) -> Job:
        job = Job(uuid.uuid4().hex[:ID_HEX_CHARS], kind, title, owner)
        with self._lock:
            self._jobs[job.id] = job
            finished = [j for j in self._jobs.values() if j.state in ("done", "error")]
            for old in sorted(finished, key=lambda j: j.created)[
                : max(0, len(self._jobs) - MAX_KEPT_JOBS)
            ]:
                del self._jobs[old.id]
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, daemon=True, name="jobs")
                self._worker.start()
        self._queue.put((job, work))
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, owner: str | None = None) -> list[Job]:
        with self._lock:
            jobs = [j for j in self._jobs.values() if owner is None or j.owner == owner]
        return sorted(jobs, key=lambda j: j.created, reverse=True)

    def _run(self) -> None:
        while True:
            job, work = self._queue.get()
            job.state, job.message = "running", "Обработка…"
            try:
                job.result = work(job)
                job.state, job.message = "done", "Готово"
            except Exception as exc:  # reported to the user; details go to the log
                log.exception("job %s failed", job.id)
                job.state = "error"
                job.message = self._describe(exc)
            finally:
                self._queue.task_done()

    def wait_idle(self, timeout: float = 30.0) -> None:
        """For tests: block until every submitted job finished."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
