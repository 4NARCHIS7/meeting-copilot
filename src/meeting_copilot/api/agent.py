"""The Mac agent's WebSocket (``/api/live/agent``), local mode only.

Browsers can open WebSockets to any site without CORS, so this route is stricter than the
rest: loopback Host and loopback client address, no ``Origin`` header at all (every
browser sends one, the native agent does not) and ``X-MC-Client: agent``, which a browser
cannot set on a WebSocket. In demo mode the route does not exist and uvicorn serves no
WebSockets.
"""

from __future__ import annotations

import json
import logging
from contextlib import suppress
from typing import Any

import anyio
from fastapi import APIRouter, WebSocket
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import State
from starlette.websockets import WebSocketDisconnect

from meeting_copilot.api.context import (
    CLIENT_HEADER,
    LOOPBACK_HOSTS,
    AppContext,
    host_name,
    is_loopback_ip,
)
from meeting_copilot.capture.protocol import (
    AGENT_CLIENT,
    AGENT_PATH,
    ProtocolError,
    StartMessage,
    decode_frame,
)
from meeting_copilot.capture.server import AgentCall
from meeting_copilot.capture.vad import VADError
from meeting_copilot.live import LiveError
from meeting_copilot.stt.base import EngineUnavailableError
from meeting_copilot.ui_text import user_message

log = logging.getLogger("meeting_copilot.api")

AGENT_START_TIMEOUT_S = 10.0  # the agent's "start" message must come this soon
NO_SPEAKERS = (
    "Собеседники не различаются: модель голосов не загрузилась (подробности в логе сервера)"
)
AGENT_BUSY = "Агент уже записывает звонок: остановите его, прежде чем начинать новый"


def routes(ctx: AppContext, state: State) -> APIRouter:
    """``state``: the app's, where the current call is kept (one at a time)."""
    router = APIRouter()
    settings, models, hub, glossary = ctx.settings, ctx.models, ctx.hub, ctx.glossary

    state.agent_call = None  # the last call, for tests
    state.agent_busy = False

    def agent_refusal(ws: WebSocket) -> tuple[int, str] | None:
        if host_name(ws.headers.get("host", "")) not in LOOPBACK_HOSTS:
            return 403, "Неожиданный заголовок Host"
        if not is_loopback_ip(ws.client.host if ws.client else ""):
            return 403, "Подключаться можно только с этого компьютера"
        if "origin" in ws.headers:
            return 403, "Веб-страницам сюда подключаться нельзя"
        if ws.headers.get(CLIENT_HEADER) != AGENT_CLIENT:
            return 403, f"Нет заголовка {CLIENT_HEADER}: {AGENT_CLIENT}"
        if state.agent_busy:
            return 409, AGENT_BUSY
        return None

    async def deny(ws: WebSocket, status: int, detail: str) -> None:
        if "websocket.http.response" in ws.scope.get("extensions", {}):
            response = JSONResponse({"detail": detail}, status_code=status)
            await ws.send_denial_response(response)
        else:  # the server cannot answer with a status: closing first means 403
            # A close reason may hold 123 bytes; Russian letters take two each.
            reason = detail.encode()[:123].decode("utf-8", "ignore")
            await ws.close(code=1008, reason=reason)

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
            return "Агент не прислал сообщение start"
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1000))
        try:
            start = StartMessage.model_validate_json(message.get("text") or "")
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "message"
            return f"Неверное сообщение start: {where}: {first['msg']}"
        try:
            vad_model = await anyio.to_thread.run_sync(models.vad)
            engine = await anyio.to_thread.run_sync(models.stt)
            await anyio.to_thread.run_sync(engine.load)
            speakers = await anyio.to_thread.run_sync(models.speakers)
        except (VADError, EngineUnavailableError) as exc:  # says what to fix; no traceback
            return user_message(exc)
        except Exception:
            log.exception("agent: loading the models failed")
            return "Не удалось загрузить модели распознавания (подробности в логе сервера)"
        try:
            call = AgentCall(
                hub,
                start,
                engine=engine,
                vad=vad_model,
                speakers=speakers,
                glossary=glossary,
                settings=settings,
                llm_factory=models.llm,
            )
        except LiveError:
            return "Сервер занят другими звонками и воспроизведениями"
        if speakers is None and settings.speakers:
            call.session.publish("notice", {"level": "warning", "message": NO_SPEAKERS})
        return call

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
                    return f"Ошибка протокола: {exc}"
            else:
                try:
                    kind = json.loads(message.get("text") or "").get("type")
                except (ValueError, AttributeError):
                    kind = None
                if kind == "stop":
                    return None
                return f"Неожиданное сообщение {kind!r}"
            if call.session.stopped:  # the Stop button on the Live screen
                return None
            if call.too_long:
                notice = "Звонок дольше 4 часов: запись остановлена"
                call.session.publish("notice", {"level": "warning", "message": notice})
                return None

    @router.websocket(AGENT_PATH)
    async def live_agent(ws: WebSocket) -> None:
        refusal = agent_refusal(ws)
        if refusal is not None:
            log.warning("agent connection refused: %s", refusal[1])
            await deny(ws, *refusal)
            return
        # Taken with no await since the check: one call at a time, also while the
        # first one is still loading its models.
        state.agent_busy = True
        try:
            await serve_agent(ws)
        finally:
            state.agent_busy = False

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
        state.agent_call = call
        folders = ctx.folders
        if folders is not None:
            folders.pause()  # no folder pass competes with the call for the CPU
        problem = None
        try:
            await send_safe(
                ws,
                {
                    "type": "started",
                    "session": call.session.id,
                    "vad": call.vad_name,
                    "stt": call.engine.name,
                },
            )
            problem = await record(ws, call)
        finally:
            try:
                # Whatever ended the call (even a server shutdown), its text is kept.
                with anyio.CancelScope(shield=True):
                    saved = await anyio.to_thread.run_sync(
                        call.finish, settings.db_path, models.embedder
                    )
                state.agent_busy = False  # the call is over: a new one may start
            finally:
                if folders is not None:
                    folders.resume()  # what changed during the call is synced now
        for message in (problem, call.save_problem):
            if message is not None:
                await send_safe(ws, {"type": "error", "message": message})
        await send_safe(ws, saved)
        with suppress(*gone):
            await ws.close()

    return router
