"""The UI's entry page, the health check, what the UI needs to know about this server,
and the model-usage ledger (local mode only)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from meeting_copilot import __version__
from meeting_copilot.api.context import AppContext
from meeting_copilot.db import schema_version
from meeting_copilot.demo import cache
from meeting_copilot.demo.limits import questions_left
from meeting_copilot.rag import usage as ledger
from meeting_copilot.rag.usage import summary as usage_summary

WEB_DIR = Path(__file__).parent.parent / "web"


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    settings, demo, db, scope_of = ctx.settings, ctx.demo, ctx.db, ctx.scope_of

    @router.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @router.get("/healthz")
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

    @router.get("/api/config")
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

    if not demo:  # the public demo keeps its spending and token counts to itself: 404

        @router.get("/api/usage")
        def api_usage(days: int = 7) -> dict[str, object]:
            days = max(1, min(days, 365))
            with db() as conn:
                rows = usage_summary(conn, days)
            return {"days": days, "rows": [asdict(r) for r in rows]}

    return router
