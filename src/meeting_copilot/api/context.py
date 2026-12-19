"""What the routes share: the models, the per-app limits and the helpers for ownership
checks, streams and uploads. One ``AppContext`` per app; each route module gets it."""

from __future__ import annotations

import ipaddress
import json
import sqlite3
import threading
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from meeting_copilot.capture.vad import SileroVAD, VADModel
from meeting_copilot.config import Mode, Settings
from meeting_copilot.db import connect
from meeting_copilot.demo.limits import StreamLimiter, give_back_quota, take_quota
from meeting_copilot.folders.sync import extractor_from
from meeting_copilot.folders.watch import FolderWatcher
from meeting_copilot.glossary import Glossary, Term
from meeting_copilot.jobs import JobQueue
from meeting_copilot.kb.embeddings import Embedder, create_embedder
from meeting_copilot.kb.search import VectorIndex
from meeting_copilot.kb.store import EXTENDED_SUFFIXES, SUPPORTED_SUFFIXES
from meeting_copilot.live import LiveHub, LiveSession
from meeting_copilot.rag.llm import LLMProvider, create_llm
from meeting_copilot.streaming import ClosingStreamingResponse
from meeting_copilot.stt import SerialSTT, STTEngine, create_engine
from meeting_copilot.ui_text import user_message
from meeting_copilot.workspace import SHARED, Scope

CLIENT_HEADER = "x-mc-client"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
# Demo: uploads saved, parsed and indexed at once. Each holds a worker thread, space in /tmp
# and CPU; the next ones wait UPLOAD_WAIT_S for a slot and then get 503, so a flood of
# uploads can neither fill the disk nor take every thread (health checks included).
UPLOAD_SLOTS = 2
UPLOAD_WAIT_S = 3.0
LIVE_PER_IP = 2  # demo: running replays per address (an office behind NAT: two visitors)
READ_ONLY = "Это демо-архив, он только для чтения. Свои файлы можно загрузить в «Базе знаний»."
MEETINGS_FULL = "Лимит песочницы: встреч загружено максимум"
DEMO_FULL = "Демо сейчас заполнено чужими файлами, попробуйте через несколько часов"
UPLOADS_USED = "Лимит загрузок с вашего адреса на сегодня исчерпан"
UPLOADS_BUSY = "Сервер занят другими загрузками, попробуйте через минуту"


def sse(event: str, data: dict, event_id: int | None = None) -> str:
    """One Server-Sent Event. JSON never contains a raw newline, so one data line suffices."""
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def host_name(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8765
        return host[1 : host.find("]")]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def is_loopback_ip(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped  # ::ffff:127.0.0.1
    return address.is_loopback


def client_ip_key(host: str) -> str:
    """The key the demo's per-address limits count under. An IPv6 client usually holds a
    whole /64 and can pick a fresh address in it for every request, so the /64 is one key;
    an IPv4-mapped address (``::ffff:203.0.113.5``) is the IPv4 address it carries. Anything
    that is not an address (``testclient``, ``unknown``) stays as it is."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        return str(ipaddress.IPv6Network((address, 64), strict=False))
    return str(address)


def upload_name(filename: str | None) -> str:
    """The client's file name without any directory part (also Windows-style)."""
    return (filename or "upload").replace("\\", "/").rsplit("/", 1)[-1][:200] or "upload"


def save_limited(upload: UploadFile, target: Path, max_bytes: int) -> int:
    size = 0
    with target.open("wb") as out:
        while chunk := upload.file.read(1 << 20):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(413, f"Файл больше {max_bytes // 2**20} MB")
            out.write(chunk)
    return size


def not_found(table: str, what: str) -> HTTPException:
    return HTTPException(404, f"{what} не найден" + ("а" if table == "meetings" else ""))


class Models:
    """Embedder, language model, STT engine and speech detector: created on first use,
    shared by requests. The STT engine serves one transcription at a time."""

    def __init__(self, settings: Settings, embedder, llm, stt, vad):
        self.settings = settings
        self._embedder: Embedder | None = embedder
        self._llm: LLMProvider | None = llm
        self._stt: STTEngine | None = SerialSTT(stt) if stt is not None else None
        self._vad: VADModel | None = vad
        self.index = VectorIndex()
        self._lock = threading.Lock()

    def embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                self._embedder = create_embedder(self.settings.embedding_model)
            return self._embedder

    def llm(self) -> LLMProvider:
        with self._lock:
            if self._llm is None:
                self._llm = create_llm(self.settings)
            return self._llm

    def stt(self) -> STTEngine:
        with self._lock:
            if self._stt is None:
                self._stt = SerialSTT(create_engine(self.settings.stt_engine))
            return self._stt

    def vad(self) -> VADModel:
        """Silero VAD; the first call may download it (VADError when that fails)."""
        with self._lock:
            if self._vad is None:
                self._vad = SileroVAD.load(self.settings.data_dir / "models")
            return self._vad


class GlossaryCache:
    """Thread-safe cache for the effective glossary (DB ``glossary_terms`` or TOML fallback)."""

    def __init__(self, db_path: Path, toml_path: Path | None) -> None:
        self._db_path = db_path
        self._toml_path = toml_path
        self._lock = threading.Lock()
        self._cached: Glossary | None = None

    def get(self) -> Glossary:
        cached = self._cached
        if cached is not None:
            return cached
        with self._lock:
            if self._cached is not None:
                return self._cached
            loaded = self._load()
            self._cached = loaded
            return loaded

    def invalidate(self) -> None:
        with self._lock:
            self._cached = None

    def _load(self) -> Glossary:
        if self._db_path.exists():
            with closing(connect(self._db_path, check_same_thread=False)) as conn:
                try:
                    rows = conn.execute(
                        "SELECT canonical, variants FROM glossary_terms ORDER BY id"
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
                if rows:
                    terms = [
                        Term(str(r["canonical"]), tuple(str(v) for v in json.loads(r["variants"])))
                        for r in rows
                    ]
                    return Glossary(terms)
                seeded = conn.execute(
                    "SELECT value FROM kb_meta WHERE key = 'glossary_seeded'"
                ).fetchone()
                if seeded and seeded[0] == "1":
                    return Glossary.empty()
        path = self._toml_path
        return Glossary.load(path) if path and Path(path).exists() else Glossary.empty()


class AppContext:
    def __init__(
        self,
        settings: Settings,
        models: Models,
        *,
        folders: FolderWatcher | None,
        replay_sleep: Callable[[float], None] | None,
    ):
        self.settings = settings
        self.demo = demo = settings.mode is Mode.DEMO
        self.models = models
        self.hub = LiveHub(one_per_owner=demo, per_address=LIVE_PER_IP if demo else None)
        self.jobs = JobQueue(describe=user_message)
        self.streams = StreamLimiter(settings.demo_max_streams)
        self.ingest_lock = threading.Lock()
        self.upload_slots = threading.BoundedSemaphore(UPLOAD_SLOTS)
        self.folders = folders
        self.replay_sleep = replay_sleep
        # Local uploads take every kind a folder does, parsed in their own worker so an
        # upload never waits behind a folder pass; the demo keeps md/txt/pdf in-process.
        self.upload_extractor = None if demo else extractor_from(settings)
        self.upload_suffixes = SUPPORTED_SUFFIXES if demo else EXTENDED_SUFFIXES
        self.glossary_cache = GlossaryCache(settings.db_path, settings.glossary_path)

    def db(self):
        # Used by one request at a time; streaming responses may resume on another thread.
        return closing(connect(self.settings.db_path, check_same_thread=False))

    def glossary(self) -> Glossary:
        return self.glossary_cache.get()

    def invalidate_glossary(self) -> None:
        self.glossary_cache.invalidate()

    @staticmethod
    def scope_of(request: Request) -> Scope:
        return request.state.scope

    @staticmethod
    def client_ip(request: Request) -> str:
        """The client's address as a limit key (see ``client_ip_key``). Behind the proxy
        uvicorn has already replaced it with X-Forwarded-For (only for
        MC_FORWARDED_ALLOW_IPS), so a client cannot spoof it."""
        return client_ip_key(request.client.host) if request.client else "unknown"

    @staticmethod
    def owned_row(conn, table: str, row_id: int, scope: Scope, what: str):
        """The row if this client may see it, else 404: other sandboxes do not exist.

        A check alone proves nothing about the next statement: whatever follows reads in
        the same snapshot (``read_snapshot``) or repeats the workspace in its own WHERE."""
        row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()  # noqa: S608
        if row is None or not scope.sees(row["workspace"]):
            raise not_found(table, what)
        return row

    @staticmethod
    def require_change(scope: Scope, workspace: str) -> None:
        if not scope.can_change(workspace):
            raise HTTPException(403, READ_ONLY)

    def delete_owned(self, table: str, row_id: int, scope: Scope, what: str) -> None:
        with self.db() as conn:
            workspace = self.owned_row(conn, table, row_id, scope, what)["workspace"]
            self.require_change(scope, workspace)
            with conn:  # the workspace again: the id may have changed hands since the check
                deleted = conn.execute(
                    f"DELETE FROM {table} WHERE id = ? AND workspace = ?",  # noqa: S608
                    (row_id, workspace),
                ).rowcount
        if not deleted:
            raise not_found(table, what)

    def own_session(self, request: Request, session_id: str) -> LiveSession:
        session = self.hub.get(session_id)
        if session is None or (self.demo and session.owner != self.scope_of(request).own):
            raise HTTPException(404, "Звонок или воспроизведение не найдены")
        return session

    def open_stream(self, request: Request) -> str | None:
        """Demo: take a slot for one more open stream (429 when full); the key to release."""
        if not self.demo:
            return None
        key = self.client_ip(request)
        if not self.streams.acquire(key):
            raise HTTPException(429, "Слишком много открытых потоков, попробуйте через минуту")
        return key

    def stream_response(
        self, body: Iterator[str] | AsyncGenerator[str, None], key: str | None
    ) -> StreamingResponse:
        if key is not None:
            if isinstance(body, AsyncGenerator):
                return ClosingStreamingResponse(
                    self.streams.guard_async(key, body),
                    media_type="text/event-stream",
                    headers=SSE_HEADERS,
                )
            body = self.streams.guard(key, body)
        # Closed as soon as the client goes away (Starlette's own iteration leaves a
        # generator to the garbage collector): see ``streaming``.
        return ClosingStreamingResponse(body, media_type="text/event-stream", headers=SSE_HEADERS)

    @contextmanager
    def upload_slot(self, request: Request) -> Iterator[None]:
        """Demo: one of UPLOAD_SLOTS uploads in progress (503 when none frees up soon), and
        one more of the address's daily uploads (429 when they are used up)."""
        if not self.demo:
            yield
            return
        if not self.upload_slots.acquire(timeout=UPLOAD_WAIT_S):
            raise HTTPException(503, UPLOADS_BUSY, headers={"Retry-After": "30"})
        try:
            quota = [(f"up:{self.client_ip(request)}", self.settings.demo_uploads_per_day)]
            with self.db() as conn:
                if not take_quota(conn, quota):
                    raise HTTPException(429, UPLOADS_USED)
            try:
                yield
            except HTTPException:  # turned down (too large, unreadable, no room): not a use
                with self.db() as conn:
                    give_back_quota(conn, quota)
                raise
        finally:
            self.upload_slots.release()

    @staticmethod
    def visitors_chunks(conn) -> int:
        """Search chunks in all visitors' sandboxes together (the archive not counted)."""
        query = "SELECT COUNT(*) FROM chunks WHERE workspace != ?"
        return conn.execute(query, (SHARED,)).fetchone()[0]
