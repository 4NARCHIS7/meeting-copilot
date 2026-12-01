"""HTTP API. Day 1 has only the health check; endpoints arrive with their stages."""

from __future__ import annotations

from fastapi import FastAPI

from meeting_copilot import __version__
from meeting_copilot.config import Settings
from meeting_copilot.db import open_db, schema_version


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="Meeting Copilot", version=__version__, docs_url=None, redoc_url=None)

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        conn = open_db(settings.db_path)
        try:
            version = schema_version(conn)
        finally:
            conn.close()
        return {
            "status": "ok",
            "version": __version__,
            "mode": settings.mode.value,
            "stt_engine": settings.stt_engine.value,
            "schema_version": version,
        }

    return app
