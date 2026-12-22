"""The FastAPI app: shared context, the request guard, static files and the routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from meeting_copilot import __version__
from meeting_copilot.api import (
    agent,
    ask,
    documents,
    folders,
    glossary,
    issues,
    live,
    meetings,
    search,
    system,
)
from meeting_copilot.api.context import (
    CLIENT_HEADER,
    LOOPBACK_HOSTS,
    AppContext,
    Models,
    host_name,
)
from meeting_copilot.capture.vad import VADModel
from meeting_copilot.config import Mode, Settings
from meeting_copilot.db import open_db
from meeting_copilot.demo.limits import RateLimiter
from meeting_copilot.demo.sandbox import (
    COOKIE,
    Sweeper,
    new_visitor_id,
    sign_visitor,
    verify_visitor,
)
from meeting_copilot.folders.sync import extractor_from, options_from
from meeting_copilot.folders.watch import FolderWatcher
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.rag.llm import LLMProvider
from meeting_copilot.speakers import SpeakerModel
from meeting_copilot.stt import STTEngine
from meeting_copilot.workspace import LOCAL, sandbox_scope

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
VISITOR_COOKIE_DAYS = 7  # the id lives longer than the data; each upload expires on its own


class WebFiles(StaticFiles):
    """The UI's files, which the browser may keep but must ask about each time (304 when
    nothing changed). Without the header it guesses for how long they are good, and after an
    update shows old modules for hours, or new ones next to old."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
    stt: STTEngine | None = None,
    vad: VADModel | None = None,
    speakers: SpeakerModel | None = None,
    replay_sleep: Callable[[float], None] | None = None,
    watch_folders: bool = False,
) -> FastAPI:
    app = FastAPI(title="Meeting Copilot", version=__version__, docs_url=None, redoc_url=None)
    demo = settings.mode is Mode.DEMO
    models = Models(settings, embedder, llm, stt, vad, speakers)
    rate = RateLimiter(settings.demo_requests_per_minute)
    secret = settings.demo_secret.get_secret_value() if demo and settings.demo_secret else ""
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
    ctx = AppContext(settings, models, folders=folders_runner, replay_sleep=replay_sleep)
    app.state.ctx = ctx
    app.state.hub, app.state.jobs, app.state.streams = ctx.hub, ctx.jobs, ctx.streams  # tests
    app.state.ingest_lock, app.state.upload_slots = ctx.ingest_lock, ctx.upload_slots
    app.state.folders = folders_runner

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "")
        if settings.mode is Mode.LOCAL and host_name(host) not in LOOPBACK_HOSTS:
            return JSONResponse({"detail": "Неожиданный заголовок Host"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc.lower() != host.lower():
                return JSONResponse({"detail": "Запрос с другого сайта отклонён"}, status_code=403)
            client_header = request.headers.get(CLIENT_HEADER)
            mcp_search_allowed = (
                settings.mode is Mode.LOCAL
                and request.method == "POST"
                and request.url.path == "/api/search"
                and client_header == "mcp"
            )
            if client_header != "web" and not mcp_search_allowed:
                return JSONResponse({"detail": f"Нет заголовка {CLIENT_HEADER}"}, status_code=403)
            if demo and not rate.allow(ctx.client_ip(request)):
                return JSONResponse(
                    {"detail": "Слишком много запросов, подождите минуту"},
                    status_code=429,
                    headers={"Retry-After": "60"},
                )
        new_visitor = None  # a visitor without a valid cookie gets one with the response
        if demo:
            visitor = verify_visitor(secret, request.cookies.get(COOKIE))
            if visitor is None:
                visitor = new_visitor = new_visitor_id()
            request.state.scope = sandbox_scope(visitor)
        else:
            request.state.scope = LOCAL
        response = await call_next(request)
        if new_visitor is not None:
            response.set_cookie(
                COOKIE,
                sign_visitor(secret, new_visitor),
                max_age=VISITOR_COOKIE_DAYS * 86400,
                path="/",
                secure=request.url.scheme == "https",
                httponly=True,
                samesite="lax",
            )
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    # Not /static: earlier versions sent those files without the header of WebFiles, and a
    # browser may still be holding them.
    app.mount("/web", WebFiles(directory=system.WEB_DIR), name="web")
    # In the order of the old single module: the first route that matches a path wins.
    app.include_router(system.routes(ctx))
    app.include_router(meetings.routes(ctx))
    app.include_router(documents.routes(ctx))
    if folders_runner is not None:
        app.include_router(folders.routes(ctx, folders_runner))
    app.include_router(search.routes(ctx))
    app.include_router(ask.routes(ctx))
    app.include_router(live.routes(ctx))
    if not demo:  # the public demo has no such route, and uvicorn no WebSockets (cli)
        app.include_router(glossary.routes(ctx))
        app.include_router(issues.routes(ctx))
        app.include_router(agent.routes(ctx, app.state))
    return app
