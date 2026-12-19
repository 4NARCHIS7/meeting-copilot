"""Live sessions: replay of a stored meeting, stop, and the session's event stream."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import suppress
from typing import Annotated, Any

import anyio
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from meeting_copilot.api.context import LIVE_PER_IP, AppContext, sse
from meeting_copilot.demo import cache
from meeting_copilot.kb.chunking import transcript_line
from meeting_copilot.kb.redact import redact_secrets, redact_value
from meeting_copilot.live import (
    LiveError,
    LiveSession,
    RollingSummarizer,
    Summarizer,
    start_replay,
    summary_payload,
)
from meeting_copilot.workspace import SHARED

KEEPALIVE_S = 15.0


async def live_stream(
    session: LiveSession, cursor: int, *, snapshot: bool = False
) -> AsyncGenerator[str, None]:
    """The session's events after ``cursor``, as SSE. It waits in the event loop, not
    in a pool thread: every open live tab would otherwise hold one of the pool's ~40
    threads, which also serve every plain endpoint (audit P4).

    ``snapshot`` on a first connection (cursor 0): one ``snapshot`` event with the screen
    so far, numbered as the last event it covers, then only what comes after it. A
    reconnect sends Last-Event-ID, so it never gets a second snapshot."""
    loop = asyncio.get_running_loop()
    changed = asyncio.Event()

    def wake() -> None:  # called by the thread that published
        with suppress(RuntimeError):  # the loop is closed: the server is shutting down
            loop.call_soon_threadsafe(changed.set)

    unsubscribe = session.subscribe(wake)
    try:
        yield "retry: 3000\n\n"
        if snapshot and cursor == 0 and (snap := session.snapshot()) is not None:
            cursor, screen = snap
            yield sse("snapshot", screen, cursor)
            if screen["state"] == "ended" and cursor >= len(session.events):
                return
        while True:
            changed.clear()  # before reading: an event published after it sets it again
            batch = session.events_after(cursor, timeout=0)
            if batch:
                for event in batch:
                    yield sse(event.type, event.data, event.id)
                    cursor = event.id
                if session.state == "ended" and cursor >= len(session.events):
                    return
                continue
            if session.state == "ended":
                return
            with anyio.move_on_after(KEEPALIVE_S) as waited:
                await changed.wait()
            if waited.cancelled_caught:
                yield ": keep-alive\n\n"
    finally:
        unsubscribe()


class ReplayBody(BaseModel):
    meeting_id: int = Field(ge=1)
    speed: float = Field(default=10.0, ge=0.5, le=60.0)
    summarize: bool = True


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    settings, demo, models, hub, db = ctx.settings, ctx.demo, ctx.models, ctx.hub, ctx.db
    scope_of, owned_row, client_ip = ctx.scope_of, ctx.owned_row, ctx.client_ip
    own_session, open_stream, stream_response = (
        ctx.own_session,
        ctx.open_stream,
        ctx.stream_response,
    )
    replay_sleep = ctx.replay_sleep

    @router.get("/api/live")
    def list_live(request: Request) -> dict[str, Any]:
        owner = scope_of(request).own if demo else None
        return {"sessions": [s.info() for s in hub.list(owner)]}

    @router.post("/api/live/replay")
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
                503, "Сервер занят другими звонками и воспроизведениями, попробуйте через минуту"
            ) from None
        return {"session": session.info()}

    @router.post("/api/live/{session_id}/stop")
    def stop_live(session_id: str, request: Request) -> dict[str, Any]:
        session = own_session(request, session_id)
        session.stop()
        return {"session": session.info()}

    @router.get("/api/live/{session_id}/context")
    def live_context(
        session_id: str,
        request: Request,
        max_segments: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        session = own_session(request, session_id)
        snap = session.snapshot()
        if snap is None:
            segments: list[dict[str, Any]] = []
            summary = summary_payload(session.summary) if session.summary else None
            notices: list[dict[str, Any]] = []
        else:
            _, screen = snap
            segments = list(screen["segments"])[-max_segments:]
            summary = screen["summary"]
            notices = list(screen["notices"])
        window = session.context_window()
        context_window_text = redact_secrets("\n".join(transcript_line(s) for s in window))
        payload: dict[str, Any] = {
            "active": session.state == "live",
            "mode": "proxy",
            "session": session.info(),
            "segments": segments,
            "summary": summary,
            "notices": notices,
            "context_window_text": context_window_text,
        }
        return redact_value(payload)

    @router.get("/api/live/{session_id}/events")
    def live_events(
        session_id: str, request: Request, after: int = 0, snapshot: bool = False
    ) -> Response:
        session = own_session(request, session_id)
        last = request.headers.get("last-event-id", "")
        cursor = int(last) if last.isdigit() else max(0, after)
        if session.state == "ended" and cursor >= len(session.events):
            return Response(status_code=204)  # tells EventSource not to reconnect
        stream_key = open_stream(request)
        return stream_response(live_stream(session, cursor, snapshot=snapshot), stream_key)

    return router
