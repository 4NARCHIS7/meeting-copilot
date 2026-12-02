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
"""

from __future__ import annotations

import json
import logging
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from meeting_copilot import __version__
from meeting_copilot.config import Mode, Settings
from meeting_copilot.db import connect, open_db, schema_version
from meeting_copilot.glossary import Glossary
from meeting_copilot.jobs import Job, JobQueue
from meeting_copilot.kb.chunking import transcript_line
from meeting_copilot.kb.embeddings import Embedder, create_embedder
from meeting_copilot.kb.search import SearchHit, VectorIndex
from meeting_copilot.kb.store import (
    SUPPORTED_SUFFIXES,
    KnowledgeBaseError,
    ingest_document,
    reindex_meeting,
    stored_embedding_model,
)
from meeting_copilot.live import LiveHub, RollingSummarizer, start_replay, summary_payload
from meeting_copilot.rag.answer import MAX_QUESTION_CHARS, ask
from meeting_copilot.rag.llm import LLMError, LLMProvider, create_llm
from meeting_copilot.rag.summary import SummaryBudgetError, stored_summary, summarize_meeting
from meeting_copilot.rag.usage import summary as usage_summary
from meeting_copilot.stt import STTEngine, create_engine
from meeting_copilot.transcripts import (
    CHANNEL_LABELS,
    format_timestamp,
    load_segments,
    save_meeting,
    transcribe_tracks,
)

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
    """Embedder, language model and STT engine: created on first use, shared by requests."""

    def __init__(self, settings: Settings, embedder, llm, stt):
        self.settings = settings
        self._embedder: Embedder | None = embedder
        self._llm: LLMProvider | None = llm
        self._stt: STTEngine | None = stt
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
                self._stt = create_engine(self.settings.stt_engine)
            return self._stt


def create_app(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
    stt: STTEngine | None = None,
    replay_sleep: Callable[[float], None] | None = None,
) -> FastAPI:
    app = FastAPI(title="Meeting Copilot", version=__version__, docs_url=None, redoc_url=None)
    models = _Models(settings, embedder, llm, stt)
    hub = LiveHub()
    jobs = JobQueue()
    app.state.hub, app.state.jobs = hub, jobs  # reachable from tests
    open_db(settings.db_path).close()  # create / migrate once at start-up, not per request

    def db():
        # Used by one request at a time; streaming responses may resume on another thread.
        return closing(connect(settings.db_path, check_same_thread=False))

    def glossary() -> Glossary:
        path = settings.glossary_path
        return Glossary.load(path) if path and Path(path).exists() else Glossary.empty()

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
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    # ----------------------------------------------------------------- UI & health

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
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

    # -------------------------------------------------------------------- meetings

    @app.get("/api/meetings")
    def list_meetings() -> dict[str, Any]:
        with db() as conn:
            rows = conn.execute(
                "SELECT m.id, m.title, m.started_at, m.duration_s, m.source_name, m.stt_engine,"
                " (SELECT COUNT(*) FROM segments s WHERE s.meeting_id = m.id) AS segments,"
                " EXISTS (SELECT 1 FROM meeting_summaries x WHERE x.meeting_id = m.id)"
                " AS has_summary FROM meetings m ORDER BY m.started_at DESC, m.id DESC"
            ).fetchall()
        return {"meetings": [dict(r) | {"has_summary": bool(r["has_summary"])} for r in rows]}

    @app.get("/api/meetings/{meeting_id}")
    def get_meeting(meeting_id: int) -> dict[str, Any]:
        with db() as conn:
            row = conn.execute(
                "SELECT id, title, started_at, duration_s, source_name, stt_engine, language"
                " FROM meetings WHERE id = ?",
                (meeting_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Встреча не найдена")
            segments = load_segments(conn, meeting_id)
            summary = stored_summary(conn, meeting_id)
        return {
            "meeting": dict(row),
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
    def delete_meeting(meeting_id: int) -> dict[str, Any]:
        with db() as conn, conn:
            deleted = conn.execute("DELETE FROM meetings WHERE id = ?", (meeting_id,)).rowcount
        if not deleted:
            raise HTTPException(404, "Встреча не найдена")
        return {"deleted": meeting_id}

    @app.post("/api/meetings/{meeting_id}/summary")
    def make_summary(meeting_id: int) -> dict[str, Any]:
        try:
            llm = models.llm()
            with db() as conn:
                summary = summarize_meeting(conn, llm, meeting_id, settings)
        except KeyError:
            raise HTTPException(404, "Встреча не найдена") from None
        except SummaryBudgetError as exc:
            raise HTTPException(429, str(exc)) from None
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from None
        return {"summary": summary_payload(summary)}

    @app.post("/api/meetings/{meeting_id}/reindex")
    def reindex(meeting_id: int, apply_glossary: bool = False) -> dict[str, Any]:
        try:
            with db() as conn:
                chunks = reindex_meeting(
                    conn,
                    models.embedder(),
                    meeting_id,
                    glossary=glossary() if apply_glossary else None,
                )
        except KnowledgeBaseError as exc:
            raise HTTPException(404 if "does not exist" in str(exc) else 409, str(exc)) from None
        return {"meeting_id": meeting_id, "chunks": chunks}

    @app.post("/api/meetings/upload")
    def upload_audio(
        file: Annotated[UploadFile, File()],
        title: Annotated[str, Form(max_length=200)] = "",
        split_stereo: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        name = _upload_name(file.filename)
        suffix = Path(name).suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            raise HTTPException(415, f"Нужен аудиофайл: {', '.join(sorted(AUDIO_SUFFIXES))}")
        uploads = settings.data_dir / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        stored = uploads / f"{uuid.uuid4().hex}{suffix}"
        try:
            _save_limited(file, stored, settings.max_audio_mb * 2**20)
        except HTTPException:
            stored.unlink(missing_ok=True)
            raise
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
                with db() as conn:
                    meeting_id = save_meeting(
                        conn,
                        title=meeting_title,
                        source_name=name,
                        duration_s=max(t.duration_s for t in tracks),
                        stt_engine=engine.name,
                        language=settings.stt_language,
                        segments=segments,
                    )
                    chunks = reindex_meeting(conn, models.embedder(), meeting_id)
                return {"meeting_id": meeting_id, "segments": len(segments), "chunks": chunks}
            finally:
                stored.unlink(missing_ok=True)  # keep the transcript, never the audio

        job = jobs.submit("transcribe", meeting_title, work)
        return {"job": job.info()}

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": [j.info() for j in jobs.list()]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Задача не найдена")
        return {"job": job.info()}

    # ------------------------------------------------------------------- documents

    @app.get("/api/documents")
    def list_documents() -> dict[str, Any]:
        with db() as conn:
            docs = conn.execute(
                "SELECT d.id, d.name, d.kind, d.size_bytes, d.pages, d.created_at,"
                " COUNT(c.id) AS chunks FROM documents d"
                " LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.id ORDER BY d.id DESC"
            ).fetchall()
            totals = conn.execute(
                "SELECT (SELECT COUNT(*) FROM chunks),"
                " (SELECT COUNT(DISTINCT meeting_id) FROM chunks WHERE meeting_id IS NOT NULL)"
            ).fetchone()
            model = stored_embedding_model(conn)
        return {
            "documents": [dict(d) for d in docs],
            "chunks": totals[0],
            "meetings_indexed": totals[1],
            "embedding_model": model[0] if model else None,
        }

    @app.get("/api/documents/{document_id}")
    def get_document(document_id: int) -> dict[str, Any]:
        with db() as conn:
            doc = conn.execute(
                "SELECT id, name, kind, size_bytes, pages, created_at FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if doc is None:
                raise HTTPException(404, "Документ не найден")
            chunks = conn.execute(
                "SELECT ordinal, page, section, text FROM chunks WHERE document_id = ?"
                " ORDER BY ordinal",
                (document_id,),
            ).fetchall()
        return {"document": dict(doc), "chunks": [dict(c) for c in chunks]}

    @app.post("/api/documents")
    def upload_document(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        name = _upload_name(file.filename)
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise HTTPException(415, f"Поддерживаются {', '.join(sorted(SUPPORTED_SUFFIXES))}")
        max_bytes = settings.max_document_mb * 2**20
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "upload"
            _save_limited(file, path, max_bytes)
            try:
                with db() as conn:
                    result = ingest_document(
                        conn, models.embedder(), path, max_bytes=max_bytes, name=name
                    )
            except KnowledgeBaseError as exc:
                raise HTTPException(422, str(exc)) from None
        return {"document": asdict(result)}

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: int) -> dict[str, Any]:
        with db() as conn, conn:
            deleted = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount
        if not deleted:
            raise HTTPException(404, "Документ не найден")
        return {"deleted": document_id}

    # ---------------------------------------------------------------------- answers

    @app.post("/api/ask")
    def api_ask(body: AskBody) -> StreamingResponse:
        context: list[SearchHit] = []
        if body.live_session_id:
            session = hub.get(body.live_session_id)
            if session is None:
                raise HTTPException(404, "Live-сессия не найдена")
            window = session.context_window()
            if window:
                context.append(
                    SearchHit(
                        chunk_id=0,
                        score=1.0,
                        text="\n".join(transcript_line(s) for s in window),
                        kind="live",
                        source_id=session.meeting_id or 0,
                        source_title=f"Текущая встреча «{session.title}»",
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

        def events() -> Iterator[str]:
            try:
                llm = models.llm()
                with db() as conn:
                    for event in ask(
                        conn,
                        models.embedder(),
                        llm,
                        body.question,
                        settings,
                        index=models.index,
                        context_hits=context,
                    ):
                        yield sse(event.type, event.data)
            except LLMError as exc:
                yield sse("error", {"message": str(exc)})
            except Exception:  # never leak internals (paths, SQL) to the client
                log.exception("ask failed")
                yield sse("error", {"message": "internal error"})

        return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)

    @app.get("/api/usage")
    def api_usage(days: int = 7) -> dict[str, object]:
        days = max(1, min(days, 365))
        with db() as conn:
            rows = usage_summary(conn, days)
        return {"days": days, "rows": [asdict(r) for r in rows]}

    # ------------------------------------------------------------------------- live

    @app.get("/api/live")
    def list_live() -> dict[str, Any]:
        return {"sessions": [s.info() for s in hub.list()]}

    @app.post("/api/live/replay")
    def replay(body: ReplayBody) -> dict[str, Any]:
        def summarizer(session):
            return RollingSummarizer(session, settings.db_path, models.llm, settings)

        try:
            session = start_replay(
                hub,
                settings.db_path,
                body.meeting_id,
                speed=body.speed,
                summarizer_factory=summarizer if body.summarize else None,
                **({"sleep": replay_sleep} if replay_sleep else {}),
            )
        except KeyError:
            raise HTTPException(404, "Встреча не найдена") from None
        except RuntimeError as exc:
            raise HTTPException(429, str(exc)) from None
        return {"session": session.info()}

    @app.post("/api/live/{session_id}/stop")
    def stop_live(session_id: str) -> dict[str, Any]:
        session = hub.get(session_id)
        if session is None:
            raise HTTPException(404, "Live-сессия не найдена")
        session.stop()
        return {"session": session.info()}

    @app.get("/api/live/{session_id}/events")
    def live_events(session_id: str, request: Request, after: int = 0) -> Response:
        session = hub.get(session_id)
        if session is None:
            raise HTTPException(404, "Live-сессия не найдена")
        last = request.headers.get("last-event-id", "")
        cursor = int(last) if last.isdigit() else max(0, after)
        if session.state == "ended" and cursor >= len(session.events):
            return Response(status_code=204)  # tells EventSource not to reconnect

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

        return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)

    return app
