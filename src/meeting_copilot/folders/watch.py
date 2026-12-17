"""Keeping connected folders in step while the server runs.

File-system events (FSEvents on macOS, inotify on Linux, through watchdog) only say
*when* to look, never *what* changed: after a quiet moment (``debounce_s``) the folder
gets a normal sync pass, which compares the disk with the index. Events are easy to get
wrong (an editor's atomic save is a create + rename + delete; a move out of the folder is
a delete; FSEvents coalesces and drops), a pass is not, and a pass over an unchanged
folder costs one walk with no file read (see the numbers in ADR 0007).

On top of events: a catch-up pass at start (what changed while nothing ran), a full pass
every ``rescan_s`` (an event lost is a change found late, not never), and another pass
soon after one that saw files still being written.

While a call is recorded the watcher is paused: no pass starts (a pass already running
finishes), events and requests are only noted, and every folder that changed is synced
as soon as the call ends. Parsing, OCR and embeddings would otherwise compete for the CPU
with the live transcription.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from meeting_copilot.db import connect
from meeting_copilot.extract.worker import Extractor
from meeting_copilot.folders import list_folders
from meeting_copilot.folders.sync import SyncOptions, SyncReport, sync_folder
from meeting_copilot.kb.embeddings import Embedder

if TYPE_CHECKING:
    from watchdog.observers.api import BaseObserver, ObservedWatch

log = logging.getLogger(__name__)

TICK_S = 0.25
RELOAD_FOLDERS_S = 5.0  # folders connected or disconnected from the CLI while we run
RESTART_S = 5.0  # after an unexpected error (say, the database stayed locked): try again
MAX_WAIT_S = 15.0  # events keep postponing a pass at most this long


def _quiet_path(rel_parts: tuple[str, ...]) -> bool:
    """Events the walk would ignore anyway: hidden entries, Office lock files."""
    return any(p.startswith((".", "~$")) for p in rel_parts)


class FolderWatcher:
    """A background thread that syncs connected folders: at start, after changes, every
    ``rescan_s``, and on request (``request_sync``, the UI's button). One pass at a time."""

    def __init__(
        self,
        db_path: Path,
        embedder: Callable[[], Embedder],
        extractor: Extractor,
        options: SyncOptions,
        *,
        data_dir: Path | None = None,
        watch: bool = True,
        debounce_s: float = 1.5,
        rescan_s: float = 600.0,
    ) -> None:
        self.db_path, self.embedder, self.extractor = db_path, embedder, extractor
        self.options, self.data_dir, self.watch = options, data_dir, watch
        self.debounce_s, self.rescan_s = debounce_s, rescan_s
        self._lock = threading.Lock()
        self._due: dict[int, float] = {}  # folder id -> monotonic time to sync at
        self._first: dict[int, float] = {}  # folder id -> first event not yet synced
        self._roots: dict[int, str] = {}
        self._last: dict[int, dict[str, Any]] = {}
        self._running: int | None = None
        self._paused = 0  # pause() calls not yet matched by resume()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._observer: BaseObserver | None = None
        self._watches: dict[int, ObservedWatch] = {}

    # -- control

    def start(self) -> FolderWatcher:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="folders", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout)
        self.extractor.close()

    def pause(self) -> None:
        """Start no pass until ``resume``: a call is being recorded. Calls nest."""
        with self._lock:
            self._paused += 1

    def resume(self) -> None:
        """Undo one ``pause``; at the last one, what was noted meanwhile is synced now."""
        with self._lock:
            self._paused = max(0, self._paused - 1)
        self._wake.set()

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused > 0

    def request_sync(self, folder_id: int | None = None) -> None:
        """Sync one folder (or every folder) now; starts the thread if needed."""
        now = time.monotonic()
        with self._lock:
            ids = [folder_id] if folder_id is not None else list(self._roots) or [-1]
            for fid in ids:
                self._due[fid] = min(self._due.get(fid, now), now)
        self.start()
        self._wake.set()

    def changed(self, folder_id: int) -> None:
        """A file-system event: sync once the folder has been quiet for ``debounce_s``,
        but no later than MAX_WAIT_S after the first event (a folder written to without
        a pause, a long copy, still gets passes)."""
        now = time.monotonic()
        with self._lock:
            first = self._first.setdefault(folder_id, now)
            self._due[folder_id] = min(now + self.debounce_s, first + MAX_WAIT_S)
        self._wake.set()

    def status(self) -> dict[int, dict[str, Any]]:
        """Per folder: syncing now or not, the last pass's report and when it ended."""
        with self._lock:
            out = {
                fid: {"syncing": fid == self._running, "last": last}
                for fid, last in self._last.items()
            }
            if self._running is not None:
                out.setdefault(self._running, {"last": None})["syncing"] = True
            now = time.monotonic()
            for fid, at in self._due.items():
                if at - now <= MAX_WAIT_S:  # soon; the periodic rescan is not "queued"
                    out.setdefault(fid, {"syncing": False, "last": None})["queued"] = True
            return out

    @property
    def watching(self) -> bool:
        return self._observer is not None

    # -- the thread

    def _run(self) -> None:
        # The thread must outlive any one failure: if it died, "sync now" and the periodic
        # passes would stop silently until the server restarts, while start() still saw
        # a thread and would not replace it.
        while not self._stop.is_set():
            try:
                self._loop()
            except Exception:
                log.exception("folder watcher failed; starting again in %.0f s", RESTART_S)
                self._stop.wait(RESTART_S)

    def _loop(self) -> None:
        with closing(connect(self.db_path)) as conn:
            self._reload(conn)
            with self._lock:  # catch-up: what changed while nothing was running
                for root_id in self._roots:
                    self._due.setdefault(root_id, time.monotonic())
            reloaded = time.monotonic()
            while not self._stop.is_set():
                if time.monotonic() - reloaded > RELOAD_FOLDERS_S:
                    self._reload(conn)
                    reloaded = time.monotonic()
                fid = None if self.paused else self._next_due()
                if fid is None:
                    self._wake.wait(TICK_S)
                    self._wake.clear()
                    continue
                if fid == -1:  # "every folder", asked before they were known
                    self._reload(conn)
                    with self._lock:
                        for other in self._roots:
                            self._due.setdefault(other, time.monotonic())
                    continue
                self._sync(conn, fid)

    def _next_due(self) -> int | None:
        now = time.monotonic()
        with self._lock:
            ready = [(at, fid) for fid, at in self._due.items() if at <= now]
            if not ready:
                return None
            _, fid = min(ready)
            del self._due[fid]
            self._first.pop(fid, None)  # events from now on ask for another pass
            return fid

    def _sync(self, conn, folder_id: int) -> None:
        if folder_id not in self._roots:
            return  # disconnected meanwhile
        with self._lock:
            self._running = folder_id
        try:
            report = sync_folder(
                conn,
                self.embedder(),
                folder_id,
                self.extractor,
                self.options,
                data_dir=self.data_dir,
                stop=self._stop,
            )
        except Exception as exc:  # one broken pass must not end the watcher
            log.exception("folder #%s: sync failed", folder_id)
            report = SyncReport(folder_id, self._roots.get(folder_id, ""), error=str(exc))
        finally:
            with self._lock:
                self._running = None
        with self._lock:
            self._last[folder_id] = asdict(report) | {"finished_at": time.time()}
            if report.pending:  # files still being written: look again once they settle
                at = time.monotonic() + self.options.settle_s + 0.5
                self._due[folder_id] = min(self._due.get(folder_id, at), at)
            if self.rescan_s > 0:
                at = time.monotonic() + self.rescan_s
                self._due.setdefault(folder_id, at)

    # -- folders and file-system events

    def _reload(self, conn) -> None:
        folders = {f.id: f.path for f in list_folders(conn)}
        with self._lock:
            for fid in set(self._roots) - set(folders):
                self._due.pop(fid, None)
                self._last.pop(fid, None)
            for fid in set(folders) - set(self._roots):
                self._due.setdefault(fid, time.monotonic())  # newly connected: sync now
            self._roots = folders
        if self.watch:
            self._rewatch(folders)

    def _rewatch(self, folders: dict[int, str]) -> None:
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError:  # pragma: no cover - a declared dependency
            return
        observer = self._observer
        if observer is None:
            observer = self._observer = Observer()
            observer.daemon = True
            observer.start()
        for fid in set(self._watches) - set(folders):
            observer.unschedule(self._watches.pop(fid))
        watcher = self

        class Handler(FileSystemEventHandler):
            def __init__(self, folder_id: int, root: str) -> None:
                self.folder_id, self.root = folder_id, Path(root)

            def on_any_event(self, event) -> None:
                if event.event_type in ("opened", "closed_no_write"):
                    return
                paths = [event.src_path, getattr(event, "dest_path", "") or ""]
                for raw in filter(None, paths):
                    try:
                        rel = Path(str(raw)).relative_to(self.root).parts
                    except ValueError:
                        continue
                    if not _quiet_path(rel):
                        watcher.changed(self.folder_id)
                        return

        for fid, root in folders.items():
            if fid in self._watches or not Path(root).is_dir():
                continue
            try:
                self._watches[fid] = observer.schedule(Handler(fid, root), root, recursive=True)
            except OSError as exc:  # inotify limits, a folder gone: periodic passes remain
                log.warning("cannot watch %s: %s", root, exc)
