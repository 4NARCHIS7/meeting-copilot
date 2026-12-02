"""HTTP API: health check and grounded answers streamed as Server-Sent Events."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from dataclasses import asdict

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from meeting_copilot import __version__
from meeting_copilot.config import Settings
from meeting_copilot.db import connect, open_db, schema_version
from meeting_copilot.kb.embeddings import Embedder, create_embedder
from meeting_copilot.kb.search import VectorIndex
from meeting_copilot.rag.answer import MAX_QUESTION_CHARS, ask
from meeting_copilot.rag.llm import LLMError, LLMProvider, create_llm
from meeting_copilot.rag.usage import summary

log = logging.getLogger("meeting_copilot.api")


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event. JSON never contains a raw newline, so one data line suffices."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class _Models:
    """Embedder and model are created on first use and shared by all requests."""

    def __init__(self, settings: Settings, embedder: Embedder | None, llm: LLMProvider | None):
        self.settings = settings
        self._embedder = embedder
        self._llm = llm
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


def create_app(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
) -> FastAPI:
    app = FastAPI(title="Meeting Copilot", version=__version__, docs_url=None, redoc_url=None)
    models = _Models(settings, embedder, llm)
    open_db(settings.db_path).close()  # create / migrate once at start-up, not per request

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        conn = connect(settings.db_path)
        try:
            version = schema_version(conn)
        finally:
            conn.close()
        return {
            "status": "ok",
            "version": __version__,
            "mode": settings.mode.value,
            "stt_engine": settings.stt_engine.value,
            "llm_provider": settings.llm_provider.value,
            "schema_version": version,
        }

    @app.post("/api/ask")
    def api_ask(body: AskBody) -> StreamingResponse:
        def events() -> Iterator[str]:
            # The generator runs in a thread pool and may resume on another thread; the
            # connection is used by this one request only, so cross-thread use is safe.
            conn = connect(settings.db_path, check_same_thread=False)
            try:
                llm = models.llm()
                for event in ask(
                    conn, models.embedder(), llm, body.question, settings, index=models.index
                ):
                    yield sse(event.type, event.data)
            except LLMError as exc:
                yield sse("error", {"message": str(exc)})
            except Exception:  # never leak internals (paths, SQL) to the client
                log.exception("ask failed")
                yield sse("error", {"message": "internal error"})
            finally:
                conn.close()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/usage")
    def api_usage(days: int = 7) -> dict[str, object]:
        days = max(1, min(days, 365))
        conn = connect(settings.db_path)
        try:
            rows = summary(conn, days)
        finally:
            conn.close()
        return {"days": days, "rows": [asdict(r) for r in rows]}

    return app
