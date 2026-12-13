"""HTTP API and the web UI.

Read endpoints are plain JSON; answers and live sessions stream as Server-Sent Events.
The UI (``web/``) is static files served from here: no separate front-end server.

Local-mode protection. The API has no login: it listens on 127.0.0.1 and holds private
meetings. A web page open in the same browser could still try to reach it, so:
* the Host header must be a loopback name (defeats DNS rebinding);
* every request that changes something must carry ``X-MC-Client: web`` and, if the browser
  sends an Origin, come from this very origin. A custom header cannot be sent cross-site
  without a CORS preflight, and no CORS is enabled, so other sites cannot forge it;
* a strict Content-Security-Policy and related headers on every response.

The Mac agent streams a call's audio over a WebSocket (``/api/live/agent``). Browsers can
open WebSockets to any site without CORS, so that route is stricter still: loopback Host
and loopback client address, no ``Origin`` header at all (every browser sends one, the
native agent does not) and ``X-MC-Client: agent``, which a browser cannot set on a
WebSocket. In demo mode the route does not exist and uvicorn serves no WebSockets.

Demo mode (``MC_MODE=demo``, stage 5) is the public web demo behind a reverse proxy:
* every visitor gets an anonymous sandbox (``demo.sandbox``): they see the shared archive
  plus their own uploads, change only their own, and the sandbox is deleted a day later;
* the archive is read-only, and its replays and example answers come from a cache built by
  ``mc seed-demo``, so they cost nothing and keep working when the daily budget is spent;
* limits per IP (changing requests per minute, open streams) and per visitor and IP
  (questions per day) on top of the atomic daily budget.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.websockets import WebSocketDisconnect

from meeting_copilot import __version__
from meeting_copilot.capture.protocol import (
    AGENT_CLIENT,
    AGENT_PATH,
    ProtocolError,
    StartMessage,
    decode_frame,
)
from meeting_copilot.capture.server import AgentCall
from meeting_copilot.capture.vad import SileroVAD, VADError, VADModel
from meeting_copilot.config import Mode, Settings
from meeting_copilot.db import connect, open_db, read_snapshot, schema_version
from meeting_copilot.demo import cache
from meeting_copilot.demo.limits import (
    RateLimiter,
    StreamLimiter,
    give_back_quota,
    questions_left,
    take_quota,
)
from meeting_copilot.demo.sandbox import (
    COOKIE,
    Sweeper,
    new_visitor_id,
    sign_visitor,
    verify_visitor,
)
from meeting_copilot.extract.ocr import installed as ocr_installed
from meeting_copilot.folders import (
    FolderError,
    folder_stats,
    get_folder,
    list_folders,
    problem_files,
)
from meeting_copilot.folders.sync import extractor_from, options_from
from meeting_copilot.folders.watch import FolderWatcher
from meeting_copilot.glossary import Glossary
from meeting_copilot.jobs import UPLOADS_DIR, Job, JobQueue
from meeting_copilot.kb.chunking import transcript_line
from meeting_copilot.kb.embeddings import Embedder, create_embedder
from meeting_copilot.kb.search import SearchHit, VectorIndex
from meeting_copilot.kb.store import (
    EXTENDED_SUFFIXES,
    SUPPORTED_SUFFIXES,
    KnowledgeBaseError,
    NotFoundError,
    PreparedDocument,
    QuotaError,
    prepare_document,
    reindex_meeting,
    store_document,
    stored_embedding_model,
)
from meeting_copilot.live import (
    LiveError,
    LiveHub,
    LiveSession,
    RollingSummarizer,
    Summarizer,
    start_replay,
    summary_payload,
)
from meeting_copilot.rag import usage as ledger
from meeting_copilot.rag.answer import MAX_QUESTION_CHARS, AskEvent, ask, refusal
from meeting_copilot.rag.llm import LLMError, LLMProvider, create_llm
from meeting_copilot.rag.prompt import LIVE_SOURCE_TITLE
from meeting_copilot.rag.summary import SummaryBudgetError, stored_summary, summarize_meeting
from meeting_copilot.rag.usage import summary as usage_summary
from meeting_copilot.streaming import ClosingStreamingResponse
from meeting_copilot.stt import SerialSTT, STTEngine, create_engine
from meeting_copilot.transcripts import (
    CHANNEL_LABELS,
    format_timestamp,
    load_segments,
    save_meeting,
    transcribe_tracks,
)
from meeting_copilot.workspace import LOCAL, SHARED, Scope, sandbox_scope

log = logging.getLogger("meeting_copilot.api")

WEB_DIR = Path(__file__).parent / "web"
CLIENT_HEADER = "x-mc-client"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
AUDIO_SUFFIXES = frozenset({".wav", ".m4a", ".mp3", ".ogg", ".opus", ".flac", ".aac", ".webm"})
KEEPALIVE_S = 15.0
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
VISITOR_COOKIE_DAYS = 7  # the id lives longer than the data; each upload expires on its own
IP_QUESTION_FACTOR = 3  # one address may ask for several visitors (an office behind NAT)
INGEST_WAIT_S = 60.0  # demo: one document is embedded at a time, the others wait this long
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
AGENT_START_TIMEOUT_S = 10.0  # the agent's "start" message must come this soon
AGENT_BUSY = "Агент уже записывает звонок: остановите его, прежде чем начинать новый"


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    live_session_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{6,40}$")


class ReplayBody(BaseModel):
    meeting_id: int = Field(ge=1)
    speed: float = Field(default=10.0, ge=0.5, le=60.0)
    summarize: bool = True


def sse(event: str, data: dict, event_id: int | None = None) -> str:
    """One Server-Sent Event. JSON never contains a raw newline, so one data line suffices."""
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _host_name(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8765
        return host[1 : host.find("]")]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _is_loopback_ip(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped  # ::ffff:127.0.0.1
    return address.is_loopback


def _upload_name(filename: str | None) -> str:
    """The client's file name without any directory part (also Windows-style)."""
    return (filename or "upload").replace("\\", "/").rsplit("/", 1)[-1][:200] or "upload"


def _save_limited(upload: UploadFile, target: Path, max_bytes: int) -> int:
    size = 0
    with open(target, "wb") as out:
        while chunk := upload.file.read(1 << 20):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(413, f"Файл больше {max_bytes // 2**20} MB")
            out.write(chunk)
    return size


class _Models:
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


def create_app(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
    stt: STTEngine | None = None,
    vad: VADModel | None = None,
    replay_sleep: Callable[[float], None] | None = None,
    watch_folders: bool = False,
) -> FastAPI:
    app = FastAPI(title="Meeting Copilot", version=__version__, docs_url=None, redoc_url=None)
    demo = settings.mode is Mode.DEMO
    models = _Models(settings, embedder, llm, stt, vad)
    hub = LiveHub(one_per_owner=demo, per_address=LIVE_PER_IP if demo else None)
    jobs = JobQueue()
    rate = RateLimiter(settings.demo_requests_per_minute)
    streams = StreamLimiter(settings.demo_max_streams)
    ingest_lock = threading.Lock()
    upload_slots = threading.BoundedSemaphore(UPLOAD_SLOTS)
    secret = settings.demo_secret.get_secret_value() if demo and settings.demo_secret else ""
    app.state.hub, app.state.jobs, app.state.streams = hub, jobs, streams  # for tests
    app.state.ingest_lock, app.state.upload_slots = ingest_lock, upload_slots
    open_db(settings.db_path).close()  # create / migrate once at start-up, not per request
    if demo:
        app.state.sweeper = Sweeper(settings.db_path, settings.demo_sandbox_ttl_hours).start()
    # Connected folders (ADR 0007): local mode only. The worker process is started on the
    # first file to parse; ``watch_folders`` (mc serve) also starts the background passes.
    folders_runner: FolderWatcher | None = None
    if not demo:
        folders_runner = FolderWatcher(
            settings.db_path,
            models.embedder,
            extractor_from(settings),
            options_from(settings),
            data_dir=settings.data_dir,
            watch=watch_folders,
            rescan_s=settings.folders_rescan_minutes * 60,
        )
        if watch_folders:
            folders_runner.start()
    app.state.folders = folders_runner
    # Local uploads take every kind a folder does, parsed in their own worker so an upload
    # never waits behind a folder pass; the demo keeps md/txt/pdf parsed in-process.
    upload_extractor = None if demo else extractor_from(settings)
    upload_suffixes = SUPPORTED_SUFFIXES if demo else EXTENDED_SUFFIXES

    def db():
        # Used by one request at a time; streaming responses may resume on another thread.
        return closing(connect(settings.db_path, check_same_thread=False))

    def glossary() -> Glossary:
        path = settings.glossary_path
        return Glossary.load(path) if path and Path(path).exists() else Glossary.empty()

    def scope_of(request: Request) -> Scope:
        return request.state.scope

    def client_ip(request: Request) -> str:
        # Behind the proxy uvicorn has already replaced it with X-Forwarded-For
        # (only for MC_FORWARDED_ALLOW_IPS), so a client cannot spoof it.
        return request.client.host if request.client else "unknown"

    def owned_row(conn, table: str, row_id: int, scope: Scope, what: str):
        """The row if this client may see it, else 404: other sandboxes do not exist.

        A check alone proves nothing about the next statement: whatever follows reads in
        the same snapshot (``read_snapshot``) or repeats the workspace in its own WHERE."""
        row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()  # noqa: S608
        if row is None or not scope.sees(row["workspace"]):
            raise HTTPException(404, f"{what} не найден" + ("а" if table == "meetings" else ""))
        return row

    def require_change(scope: Scope, workspace: str) -> None:
        if not scope.can_change(workspace):
            raise HTTPException(403, READ_ONLY)

    def delete_owned(table: str, row_id: int, scope: Scope, what: str) -> None:
        with db() as conn:
            workspace = owned_row(conn, table, row_id, scope, what)["workspace"]
            require_change(scope, workspace)
            with conn:  # the workspace again: the id may have changed hands since the check
                deleted = conn.execute(
                    f"DELETE FROM {table} WHERE id = ? AND workspace = ?",  # noqa: S608
                    (row_id, workspace),
                ).rowcount
        if not deleted:
            raise HTTPException(404, f"{what} не найден" + ("а" if table == "meetings" else ""))

    def open_stream(request: Request) -> str | None:
        """Demo: take a slot for one more open stream (429 when full); the key to release."""
        if not demo:
            return None
        key = client_ip(request)
        if not streams.acquire(key):
            raise HTTPException(429, "Слишком много открытых потоков, попробуйте через минуту")
        return key

    def stream_response(body: Iterator[str], key: str | None) -> StreamingResponse:
        if key is not None:
            body = streams.guard(key, body)
        # Closed as soon as the client goes away (Starlette's own iteration leaves a
        # generator to the garbage collector): see ``streaming``.
        return ClosingStreamingResponse(body, media_type="text/event-stream", headers=SSE_HEADERS)

    @contextmanager
    def upload_slot(request: Request) -> Iterator[None]:
        """Demo: one of UPLOAD_SLOTS uploads in progress (503 when none frees up soon), and
        one more of the address's daily uploads (429 when they are used up)."""
        if not demo:
            yield
            return
        if not upload_slots.acquire(timeout=UPLOAD_WAIT_S):
            raise HTTPException(503, UPLOADS_BUSY, headers={"Retry-After": "30"})
        try:
            quota = [(f"up:{client_ip(request)}", settings.demo_uploads_per_day)]
            with db() as conn:
                if not take_quota(conn, quota):
                    raise HTTPException(429, UPLOADS_USED)
            try:
                yield
            except HTTPException:  # turned down (too large, unreadable, no room): not a use
                with db() as conn:
                    give_back_quota(conn, quota)
                raise
        finally:
            upload_slots.release()

    def visitors_chunks(conn) -> int:
        """Search chunks in all visitors' sandboxes together (the archive not counted)."""
        query = "SELECT COUNT(*) FROM chunks WHERE workspace != ?"
        return conn.execute(query, (SHARED,)).fetchone()[0]

    # ------------------------------------------------------------------ protection

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "")
        if settings.mode is Mode.LOCAL and _host_name(host) not in LOOPBACK_HOSTS:
            return JSONResponse({"detail": "Unexpected Host header"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc.lower() != host.lower():
                return JSONResponse({"detail": "Cross-origin request refused"}, status_code=403)
            if request.headers.get(CLIENT_HEADER) != "web":
                return JSONResponse({"detail": f"Missing {CLIENT_HEADER} header"}, status_code=403)
            if demo and not rate.allow(client_ip(request)):
                return JSONResponse(
                    {"detail": "Слишком много запросов, подождите минуту"},
                    status_code=429,
                    headers={"Retry-After": "60"},
                )
        visitor = None
        fresh = False
        if demo:
            visitor = verify_visitor(secret, request.cookies.get(COOKIE))
            fresh = visitor is None
            visitor = visitor or new_visitor_id()
            request.state.scope = sandbox_scope(visitor)
        else:
            request.state.scope = LOCAL
        response = await call_next(request)
        if demo and fresh:
            response.set_cookie(
                COOKIE,
                sign_visitor(secret, visitor),
                max_age=VISITOR_COOKIE_DAYS * 86400,
                path="/",
                secure=request.url.scheme == "https",
                httponly=True,
                samesite="lax",
            )
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    # ----------------------------------------------------------------- UI & health

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        # On the event loop, not in the thread pool: when uploads or streams hold every
        # worker thread the container must still look alive (one quick read, WAL never
        # makes a reader wait for a writer).
        with db() as conn:
            version = schema_version(conn)
        return {
            "status": "ok",
            "version": __version__,
            "mode": settings.mode.value,
            "stt_engine": settings.stt_engine.value,
            "llm_provider": settings.llm_provider.value,
            "schema_version": version,
        }

    @app.get("/api/config")
    def api_config(request: Request) -> dict[str, Any]:
        """What the UI needs to know about this server: demo banner, examples, limits."""
        if not demo:
            return {"mode": settings.mode.value, "demo": None}
        scope = scope_of(request)
        with db() as conn:
            examples = cache.example_questions(conn)
            left = questions_left(conn, f"v:{scope.own}", settings.demo_questions_per_day)
            committed = ledger.committed_today(conn)
        return {
            "mode": settings.mode.value,
            "demo": {
                "examples": examples,
                "sandbox_ttl_hours": settings.demo_sandbox_ttl_hours,
                "questions_per_day": settings.demo_questions_per_day,
                "questions_left": left,
                "budget_exhausted": committed >= settings.llm_daily_budget_usd,
                "audio_upload": settings.demo_audio_upload,
                "max_document_mb": settings.max_document_mb,
                "max_documents": settings.demo_max_documents,
            },
        }

    # -------------------------------------------------------------------- meetings

    def meeting_payload(row, scope: Scope) -> dict[str, Any]:
        keys = ("id", "title", "started_at", "duration_s", "source_name", "stt_engine", "language")
        present = set(row.keys())
        return {k: row[k] for k in keys if k in present} | {
            "shared": row["workspace"] == SHARED,
            "editable": scope.can_change(row["workspace"]),
        }

    @app.get("/api/meetings")
    def list_meetings(request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        where, params = scope.where("m.workspace")
        with db() as conn:
            rows = conn.execute(
                "SELECT m.id, m.workspace, m.title, m.started_at, m.duration_s,"  # noqa: S608
                " m.source_name, m.stt_engine,"
                " (SELECT COUNT(*) FROM segments s WHERE s.meeting_id = m.id) AS segments,"
                " EXISTS (SELECT 1 FROM meeting_summaries x"
                f" WHERE x.meeting_id = m.id) AS has_summary FROM meetings m WHERE {where}"
                " ORDER BY m.started_at DESC, m.id DESC",
                params,
            ).fetchall()
        return {
            "meetings": [
                meeting_payload(r, scope)
                | {"segments": r["segments"], "has_summary": bool(r["has_summary"])}
                for r in rows
            ]
        }

    @app.get("/api/meetings/{meeting_id}")
    def get_meeting(meeting_id: int, request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn, read_snapshot(conn):
            row = owned_row(conn, "meetings", meeting_id, scope, "Встреча")
            segments = load_segments(conn, meeting_id)
            summary = stored_summary(conn, meeting_id)
        return {
            "meeting": meeting_payload(row, scope),
            "segments": [
                {
                    "id": i,
                    "channel": s.channel.value,
                    "label": CHANNEL_LABELS[s.channel],
                    "speaker": s.speaker,
                    "t_start": s.t_start,
                    "t_end": s.t_end,
                    "timestamp": format_timestamp(s.t_start),
                    "text": s.text,
                }
                for i, s in enumerate(segments, start=1)
            ],
            "summary": summary_payload(summary) if summary else None,
        }

    @app.delete("/api/meetings/{meeting_id}")
    def delete_meeting(meeting_id: int, request: Request) -> dict[str, Any]:
        delete_owned("meetings", meeting_id, scope_of(request), "Встреча")
        return {"deleted": meeting_id}

    @app.post("/api/meetings/{meeting_id}/summary")
    def make_summary(meeting_id: int, request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn:
            workspace = owned_row(conn, "meetings", meeting_id, scope, "Встреча")["workspace"]
            require_change(scope, workspace)
            # Demo: one summary per meeting. Asking again returns it instead of paying again,
            # so summaries are bounded by the daily upload quota.
            existing = stored_summary(conn, meeting_id) if demo else None
        if existing is not None:
            return {"summary": summary_payload(existing)}
        try:
            llm = models.llm()
            with db() as conn:
                summary = summarize_meeting(conn, llm, meeting_id, settings, workspace=workspace)
        except KeyError:
            raise HTTPException(404, "Встреча не найдена") from None
        except SummaryBudgetError as exc:
            raise HTTPException(429, str(exc)) from None
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from None
        return {"summary": summary_payload(summary)}

    @app.post("/api/meetings/{meeting_id}/reindex")
    def reindex(meeting_id: int, request: Request, apply_glossary: bool = False) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn:
            workspace = owned_row(conn, "meetings", meeting_id, scope, "Встреча")["workspace"]
            require_change(scope, workspace)
        try:
            with db() as conn:
                chunks = reindex_meeting(
                    conn,
                    models.embedder(),
                    meeting_id,
                    glossary=glossary() if apply_glossary else None,
                    workspace=workspace,
                )
        except NotFoundError as exc:
            raise HTTPException(404, str(exc)) from None
        except KnowledgeBaseError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"meeting_id": meeting_id, "chunks": chunks}

    def meetings_full(conn, workspace: str) -> bool:
        own = conn.execute(
            "SELECT COUNT(*) FROM meetings WHERE workspace = ?", (workspace,)
        ).fetchone()[0]
        return own >= settings.demo_max_documents

    @app.post("/api/meetings/upload")
    def upload_audio(
        request: Request,
        file: Annotated[UploadFile, File()],
        title: Annotated[str, Form(max_length=200)] = "",
        split_stereo: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        scope = scope_of(request)
        if demo:
            if not settings.demo_audio_upload:
                raise HTTPException(403, "В демо загрузка аудио отключена")
            with db() as conn:
                if meetings_full(conn, scope.own):  # early answer; checked again in the job
                    raise HTTPException(429, MEETINGS_FULL)
        name = _upload_name(file.filename)
        suffix = Path(name).suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            raise HTTPException(415, f"Нужен аудиофайл: {', '.join(sorted(AUDIO_SUFFIXES))}")
        uploads = settings.data_dir / UPLOADS_DIR
        uploads.mkdir(parents=True, exist_ok=True)
        stored = uploads / f"{uuid.uuid4().hex}{suffix}"
        with upload_slot(request):
            try:
                _save_limited(file, stored, settings.max_audio_mb * 2**20)
            except BaseException:  # too large, or the disk is full: no half-written file
                stored.unlink(missing_ok=True)
                raise
            finally:
                file.file.close()  # the request's own copy: free its space in /tmp now
        meeting_title = title.strip() or Path(name).stem

        def work(job: Job) -> dict[str, Any]:
            from meeting_copilot.audio import load_tracks

            try:
                job.message = "Распознаю речь…"
                tracks = load_tracks(stored, split_stereo=split_stereo)
                engine = models.stt()
                segments = transcribe_tracks(
                    tracks, engine, language=settings.stt_language, glossary=glossary()
                )
                job.message = "Индексирую…"
                # Demo: the limit is checked again where the meeting is added, under the
                # lock, so parallel uploads cannot all pass the check made at request time.
                with ingest_lock if demo else nullcontext(), db() as conn:
                    if demo and meetings_full(conn, scope.own):
                        raise ValueError(MEETINGS_FULL)  # the job's message
                    if demo and visitors_chunks(conn) >= settings.demo_max_total_chunks:
                        raise ValueError(DEMO_FULL)
                    meeting_id = save_meeting(
                        conn,
                        title=meeting_title,
                        source_name=name,
                        duration_s=max(t.duration_s for t in tracks),
                        stt_engine=engine.name,
                        language=settings.stt_language,
                        segments=segments,
                        workspace=scope.own,
                    )
                    chunks = reindex_meeting(conn, models.embedder(), meeting_id)
                return {"meeting_id": meeting_id, "segments": len(segments), "chunks": chunks}
            finally:
                stored.unlink(missing_ok=True)  # keep the transcript, never the audio

        job = jobs.submit("transcribe", meeting_title, work, owner=scope.own)
        return {"job": job.info()}

    @app.get("/api/jobs")
    def list_jobs(request: Request) -> dict[str, Any]:
        owner = scope_of(request).own if demo else None
        return {"jobs": [j.info() for j in jobs.list(owner)]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, request: Request) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None or (demo and job.owner != scope_of(request).own):
            raise HTTPException(404, "Задача не найдена")
        return {"job": job.info()}

    # ------------------------------------------------------------------- documents

    def document_payload(row, scope: Scope) -> dict[str, Any]:
        keys = ("id", "name", "kind", "size_bytes", "pages", "created_at")
        present = set(row.keys())  # sqlite3.Row: "in" looks at values, not names
        return {k: row[k] for k in keys} | {
            "shared": row["workspace"] == SHARED,
            "editable": scope.can_change(row["workspace"]),
            # Held by a connected folder: it goes away with its file, not from here.
            "in_folder": bool(row["in_folder"]) if "in_folder" in present else False,
        }

    def sandbox_room(conn, workspace: str) -> tuple[int, bool]:
        """Demo: how many search chunks the sandbox's next document may have, and whether
        that is the demo's limit (all visitors together) rather than the sandbox's.

        429 when the sandbox already holds its maximum number of documents, 503 when the
        visitors' sandboxes together hold the demo's maximum of chunks: the database (and
        each chunk is capped in length) cannot grow without bound however many visitor
        ids one client makes up."""
        docs, own = conn.execute(
            "SELECT (SELECT COUNT(*) FROM documents WHERE workspace = ?),"
            " (SELECT COUNT(*) FROM chunks WHERE workspace = ?)",
            (workspace, workspace),
        ).fetchone()
        if docs >= settings.demo_max_documents:
            raise HTTPException(
                429, f"Лимит песочницы: не больше {settings.demo_max_documents} документов"
            )
        everybody = visitors_chunks(conn)
        if everybody >= settings.demo_max_total_chunks:
            raise HTTPException(503, DEMO_FULL)
        own_room = settings.demo_max_chunks - own
        demo_room = settings.demo_max_total_chunks - everybody
        return min(own_room, demo_room), demo_room < own_room

    @app.get("/api/documents")
    def list_documents(request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        where, params = scope.where("workspace")
        with db() as conn:
            docs = conn.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id)"  # noqa: S608
                " AS chunks, EXISTS(SELECT 1 FROM folder_files ff WHERE ff.document_id = d.id)"
                f" AS in_folder FROM documents d WHERE {where} ORDER BY d.id DESC",
                params,
            ).fetchall()
            totals = conn.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT meeting_id) FROM chunks WHERE {where}",  # noqa: S608
                params,
            ).fetchone()
            model = stored_embedding_model(conn)
        return {
            "documents": [document_payload(d, scope) | {"chunks": d["chunks"]} for d in docs],
            "chunks": totals[0],
            "meetings_indexed": totals[1],
            "embedding_model": model[0] if model else None,
        }

    @app.get("/api/documents/{document_id}")
    def get_document(document_id: int, request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn, read_snapshot(conn):
            doc = owned_row(conn, "documents", document_id, scope, "Документ")
            chunks = conn.execute(
                "SELECT ordinal, page, section, text FROM chunks"
                " WHERE document_id = ? AND workspace = ? ORDER BY ordinal",
                (document_id, doc["workspace"]),
            ).fetchall()
        return {"document": document_payload(doc, scope), "chunks": [dict(c) for c in chunks]}

    def read_document(file: UploadFile, name: str, max_bytes: int) -> PreparedDocument:
        """Save, parse and chunk an uploaded document. Needs no lock: several uploads may
        do this at once, only storing them takes turns."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "upload"
            try:
                _save_limited(file, path, max_bytes)
            finally:
                file.file.close()  # the request's own copy: free its space in /tmp now
            try:
                return prepare_document(
                    path, max_bytes=max_bytes, name=name, extractor=upload_extractor
                )
            except KnowledgeBaseError as exc:
                raise HTTPException(422, str(exc)) from None

    @app.post("/api/documents")
    def upload_document(request: Request, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        scope = scope_of(request)
        name = _upload_name(file.filename)
        if Path(name).suffix.lower() not in upload_suffixes:
            raise HTTPException(415, f"Поддерживаются {', '.join(sorted(upload_suffixes))}")
        if demo:  # early answer for a full sandbox, before reading the body and waiting
            with db() as conn:
                sandbox_room(conn, scope.own)
        with upload_slot(request):
            doc = read_document(file, name, settings.max_document_mb * 2**20)
            # Demo: embeddings take the CPU, so documents are stored one at a time. The
            # lock also makes "check the sandbox limits, then add" one step: a visitor's
            # parallel uploads cannot all pass the check before any of them is added.
            if demo and not ingest_lock.acquire(timeout=INGEST_WAIT_S):
                raise HTTPException(503, "Сервер занят индексацией, попробуйте через минуту")
            demo_limit = False
            try:
                with db() as conn:
                    room = None
                    if demo:
                        room, demo_limit = sandbox_room(conn, scope.own)
                    result = store_document(
                        conn, models.embedder(), doc, workspace=scope.own, max_chunks=room
                    )
            except QuotaError:
                if demo_limit:
                    raise HTTPException(503, DEMO_FULL) from None
                raise HTTPException(
                    413,
                    f"Лимит песочницы: документ не помещается в {settings.demo_max_chunks}"
                    " фрагментов поиска на посетителя. Возьмите файл поменьше.",
                ) from None
            except KnowledgeBaseError as exc:
                raise HTTPException(422, str(exc)) from None
            finally:
                if demo:
                    ingest_lock.release()
        return {"document": asdict(result)}

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: int, request: Request) -> dict[str, Any]:
        holder = None
        if not demo:  # the demo has no connected folders
            with db() as conn:
                holder = conn.execute(
                    "SELECT f.path, ff.rel_path FROM folder_files ff JOIN folders f"
                    " ON f.id = ff.folder_id WHERE ff.document_id = ? LIMIT 1",
                    (document_id,),
                ).fetchone()
        if holder is not None:
            # It would come back with the next pass: the file is what to remove.
            raise HTTPException(
                409,
                f"Документ из подключённой папки ({holder['path']}/{holder['rel_path']}):"
                " удалите или переместите файл, либо отключите папку (mc folders remove)",
            )
        delete_owned("documents", document_id, scope_of(request), "Документ")
        return {"deleted": document_id}

    # ------------------------------------------------------------- connected folders
    # Local mode only: in the demo these routes do not exist (404). Folders are connected
    # from the command line; the UI shows them and can ask for a pass, nothing more.

    if folders_runner is not None:
        runner = folders_runner

        def folder_payload(conn, folder, state: dict[str, Any]) -> dict[str, Any]:
            last = state.get("last") or {}
            return {
                "id": folder.id,
                "path": folder.path,
                "name": folder.name,
                "synced_at": folder.synced_at,
                "sync_ms": folder.sync_ms,
                "error": folder.error or last.get("error"),
                "stats": folder_stats(conn, folder.id),
                "syncing": bool(state.get("syncing")),
                "queued": bool(state.get("queued")),
            }

        @app.get("/api/folders")
        def api_folders() -> dict[str, Any]:
            status = runner.status()
            with db() as conn:
                folders = [
                    folder_payload(conn, f, status.get(f.id, {})) for f in list_folders(conn)
                ]
            return {
                "folders": folders,
                "watching": runner.watching,
                "ocr": settings.folders_ocr and ocr_installed(),
            }

        @app.get("/api/folders/{folder_id}")
        def api_folder(folder_id: int) -> dict[str, Any]:
            with db() as conn:
                try:
                    folder = get_folder(conn, folder_id)
                except FolderError:
                    raise HTTPException(404, "Папка не подключена") from None
                payload = folder_payload(conn, folder, runner.status().get(folder_id, {}))
                return payload | {"problems": problem_files(conn, folder_id)}

        @app.post("/api/folders/{folder_id}/sync", status_code=202)
        def api_folder_sync(folder_id: int) -> dict[str, Any]:
            with db() as conn:
                try:
                    get_folder(conn, folder_id)
                except FolderError:
                    raise HTTPException(404, "Папка не подключена") from None
            runner.request_sync(folder_id)
            return {"queued": folder_id}

    # ---------------------------------------------------------------------- answers

    def own_session(request: Request, session_id: str) -> LiveSession:
        session = hub.get(session_id)
        if session is None or (demo and session.owner != scope_of(request).own):
            raise HTTPException(404, "Live-сессия не найдена")
        return session

    @app.post("/api/ask")
    def api_ask(body: AskBody, request: Request) -> StreamingResponse:
        scope = scope_of(request)
        context: list[SearchHit] = []
        if body.live_session_id:
            session = own_session(request, body.live_session_id)
            window = session.context_window()
            if window:
                context.append(
                    SearchHit(
                        chunk_id=0,
                        score=1.0,
                        text="\n".join(transcript_line(s) for s in window),
                        kind="live",
                        source_id=session.meeting_id or 0,
                        source_title=f"{LIVE_SOURCE_TITLE} «{session.title}»",
                        source_date=None,
                        t_start=window[0].t_start,
                        t_end=window[-1].t_end,
                        page=None,
                        section=None,
                        fts_rank=None,
                        vector_rank=None,
                        vector_score=None,
                    )
                )

        ip = client_ip(request)
        cached: list[AskEvent] | None = None
        if demo and not context:  # example questions: the stored answer, free and instant
            with db() as conn:
                cached = cache.cached_answer(conn, body.question)
        stream_key = open_stream(request)

        quotas = [
            (f"v:{scope.own}", settings.demo_questions_per_day),
            (f"ip:{ip}", settings.demo_questions_per_day * IP_QUESTION_FACTOR),
        ]

        def events() -> Iterator[str]:
            if cached is not None:
                for event in cached:
                    yield sse(event.type, event.data)
                return
            taken = False  # a question of the visitor's daily quota, given back if unused
            try:
                with db() as conn:
                    if demo:
                        if not take_quota(conn, quotas):
                            event = refusal("visitor_limit")
                            yield sse(event.type, event.data)
                            return
                        taken = True
                    llm = models.llm()
                    for event in ask(
                        conn,
                        models.embedder(),
                        llm,
                        body.question,
                        settings,
                        index=models.index,
                        context_hits=context,
                        workspaces=scope.visible,
                    ):
                        if taken and event.spent_nothing:
                            give_back_quota(conn, quotas)
                            taken = False
                        yield sse(event.type, event.data)
            except LLMError as exc:  # e.g. no key: the model was never called
                if taken:
                    with db() as conn:
                        give_back_quota(conn, quotas)
                yield sse("error", {"message": str(exc)})
            except Exception:  # never leak internals (paths, SQL) to the client
                log.exception("ask failed")
                yield sse("error", {"message": "internal error"})

        return stream_response(events(), stream_key)

    @app.get("/api/usage")
    def api_usage(days: int = 7) -> dict[str, object]:
        days = max(1, min(days, 365))
        with db() as conn:
            rows = usage_summary(conn, days)
        return {"days": days, "rows": [asdict(r) for r in rows]}

    # ------------------------------------------------------------------------- live

    @app.get("/api/live")
    def list_live(request: Request) -> dict[str, Any]:
        owner = scope_of(request).own if demo else None
        return {"sessions": [s.info() for s in hub.list(owner)]}

    @app.post("/api/live/replay")
    def replay(body: ReplayBody, request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn:
            meeting = owned_row(conn, "meetings", body.meeting_id, scope, "Встреча")
            # The demo archive replays with the summaries `mc seed-demo` stored: no model call.
            checkpoints = (
                cache.replay_summaries(conn, body.meeting_id)
                if demo and meeting["workspace"] == SHARED
                else None
            )

        def summarizer(session: LiveSession) -> Summarizer:
            if checkpoints is not None:
                return cache.CachedSummarizer(session, checkpoints)
            return RollingSummarizer(session, settings.db_path, models.llm, settings)

        try:
            session = start_replay(
                hub,
                settings.db_path,
                body.meeting_id,
                speed=body.speed,
                summarizer_factory=summarizer if body.summarize else None,
                owner=scope.own,
                workspace=meeting["workspace"],
                address=client_ip(request) if demo else None,
                sleep=replay_sleep,
            )
        except KeyError:
            raise HTTPException(404, "Встреча не найдена") from None
        except LiveError as exc:
            if exc.per_address:
                raise HTTPException(
                    429,
                    f"С вашего адреса уже идут {LIVE_PER_IP} воспроизведения:"
                    " остановите одно из них",
                ) from None
            raise HTTPException(
                503, "Сервер занят другими live-сессиями, попробуйте через минуту"
            ) from None
        return {"session": session.info()}

    @app.post("/api/live/{session_id}/stop")
    def stop_live(session_id: str, request: Request) -> dict[str, Any]:
        session = own_session(request, session_id)
        session.stop()
        return {"session": session.info()}

    @app.get("/api/live/{session_id}/events")
    def live_events(session_id: str, request: Request, after: int = 0) -> Response:
        session = own_session(request, session_id)
        last = request.headers.get("last-event-id", "")
        cursor = int(last) if last.isdigit() else max(0, after)
        if session.state == "ended" and cursor >= len(session.events):
            return Response(status_code=204)  # tells EventSource not to reconnect
        stream_key = open_stream(request)

        def events() -> Iterator[str]:
            nonlocal cursor
            yield "retry: 3000\n\n"
            while True:
                batch = session.events_after(cursor, timeout=KEEPALIVE_S)
                if not batch:
                    if session.state == "ended":
                        return
                    yield ": keep-alive\n\n"
                    continue
                for event in batch:
                    yield sse(event.type, event.data, event.id)
                    cursor = event.id
                if session.state == "ended" and cursor >= len(session.events):
                    return

        return stream_response(events(), stream_key)

    # -------------------------------------------------------------------- Mac agent

    if not demo:  # the public demo has no such route, and uvicorn no WebSockets (cli)
        app.state.agent_call = None  # the last call, for tests
        app.state.agent_busy = False

        def agent_refusal(ws: WebSocket) -> tuple[int, str] | None:
            if _host_name(ws.headers.get("host", "")) not in LOOPBACK_HOSTS:
                return 403, "Unexpected Host header"
            if not _is_loopback_ip(ws.client.host if ws.client else ""):
                return 403, "Only this computer may connect"
            if "origin" in ws.headers:
                return 403, "Web pages may not connect here"
            if ws.headers.get(CLIENT_HEADER) != AGENT_CLIENT:
                return 403, f"Missing {CLIENT_HEADER}: {AGENT_CLIENT} header"
            if app.state.agent_busy:
                return 409, AGENT_BUSY
            return None

        async def deny(ws: WebSocket, status: int, detail: str) -> None:
            if "websocket.http.response" in ws.scope.get("extensions", {}):
                response = JSONResponse({"detail": detail}, status_code=status)
                await ws.send_denial_response(response)
            else:  # the server cannot answer with a status: closing first means 403
                await ws.close(code=1008, reason=detail[:120])

        gone = (WebSocketDisconnect, RuntimeError, OSError)  # the agent closed or vanished

        async def send_safe(ws: WebSocket, message: dict[str, Any]) -> None:
            with suppress(*gone):  # the call is saved all the same
                await ws.send_json(message)

        async def start_call(ws: WebSocket) -> AgentCall | str:
            """The agent's start message, the models, the session. A str: what went wrong."""
            try:
                with anyio.fail_after(AGENT_START_TIMEOUT_S):
                    message = await ws.receive()
            except TimeoutError:
                return "no start message"
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            try:
                start = StartMessage.model_validate_json(message.get("text") or "")
            except ValidationError as exc:
                first = exc.errors()[0]
                where = ".".join(str(p) for p in first["loc"]) or "message"
                return f"bad start message: {where}: {first['msg']}"
            try:
                vad_model = await anyio.to_thread.run_sync(models.vad)
                engine = await anyio.to_thread.run_sync(models.stt)
                await anyio.to_thread.run_sync(engine.load)
            except VADError as exc:
                return str(exc)
            except Exception:
                log.exception("agent: loading the models failed")
                return "Не удалось загрузить модели распознавания (подробности в логе сервера)"
            try:
                return AgentCall(
                    hub,
                    start,
                    engine=engine,
                    vad=vad_model,
                    glossary=glossary(),
                    settings=settings,
                    llm_factory=models.llm,
                )
            except LiveError:
                return "Сервер занят другими live-сессиями"

        async def record(ws: WebSocket, call: AgentCall) -> str | None:
            """Frames until stop, disconnect, a stop from the web or the length limit.
            Returns a protocol error to report, if that is what ended it."""
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return None
                if message.get("bytes") is not None:
                    try:
                        channel, samples = decode_frame(message["bytes"])
                        await anyio.to_thread.run_sync(call.feed, channel, samples)
                    except (ProtocolError, ValueError) as exc:
                        return str(exc)
                else:
                    try:
                        kind = json.loads(message.get("text") or "").get("type")
                    except (ValueError, AttributeError):
                        kind = None
                    if kind == "stop":
                        return None
                    return f"unexpected message {kind!r}"
                if call.session.stopped:  # the Stop button on the Live screen
                    return None
                if call.too_long:
                    message = "Звонок дольше 4 часов: запись остановлена"
                    call.session.publish("notice", {"level": "warning", "message": message})
                    return None

        @app.websocket(AGENT_PATH)
        async def live_agent(ws: WebSocket) -> None:
            refusal = agent_refusal(ws)
            if refusal is not None:
                log.warning("agent connection refused: %s", refusal[1])
                await deny(ws, *refusal)
                return
            # Taken with no await since the check: one call at a time, also while the
            # first one is still loading its models.
            app.state.agent_busy = True
            try:
                await serve_agent(ws)
            finally:
                app.state.agent_busy = False

        async def serve_agent(ws: WebSocket) -> None:
            await ws.accept()
            try:
                call = await start_call(ws)
            except WebSocketDisconnect:
                return
            if isinstance(call, str):
                await send_safe(ws, {"type": "error", "message": call})
                with suppress(*gone):
                    await ws.close(code=1008)
                return
            app.state.agent_call = call
            await send_safe(
                ws,
                {
                    "type": "started",
                    "session": call.session.id,
                    "vad": call.vad_name,
                    "stt": call.engine.name,
                },
            )
            problem = None
            try:
                problem = await record(ws, call)
            finally:
                # Whatever ended the call (even a server shutdown), its text is kept.
                with anyio.CancelScope(shield=True):
                    saved = await anyio.to_thread.run_sync(
                        call.finish, settings.db_path, models.embedder
                    )
                app.state.agent_busy = False  # the call is over: a new one may start
            for message in (problem, call.save_problem):
                if message is not None:
                    await send_safe(ws, {"type": "error", "message": message})
            await send_safe(ws, saved)
            with suppress(*gone):
                await ws.close()

    return app
