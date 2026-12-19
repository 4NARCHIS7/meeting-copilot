"""Connected folders (ADR 0007), local mode only: in the demo these routes do not exist.
Folders are connected from the command line; the UI shows them and can ask for a pass."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from meeting_copilot.api.context import AppContext
from meeting_copilot.extract.ocr import installed as ocr_installed
from meeting_copilot.folders import (
    FolderError,
    folder_stats,
    get_folder,
    list_folders,
    problem_files,
)
from meeting_copilot.folders.watch import FolderWatcher
from meeting_copilot.ui_text import file_reason, folder_error


def routes(ctx: AppContext, runner: FolderWatcher) -> APIRouter:
    router = APIRouter()
    settings, db = ctx.settings, ctx.db

    def folder_payload(conn, folder, state: dict[str, Any]) -> dict[str, Any]:
        last = state.get("last") or {}
        return {
            "id": folder.id,
            "path": folder.path,
            "name": folder.name,
            "synced_at": folder.synced_at,
            "sync_ms": folder.sync_ms,
            # In Russian: the stored error by its codes, or a pass that broke (see the log).
            "error": folder_error(folder.error_notes)
            if folder.error or last.get("error")
            else None,
            "stats": folder_stats(conn, folder.id),
            "syncing": bool(state.get("syncing")),
            "queued": bool(state.get("queued")),
        }

    @router.get("/api/folders")
    def api_folders() -> dict[str, Any]:
        status = runner.status()
        with db() as conn:
            folders = [folder_payload(conn, f, status.get(f.id, {})) for f in list_folders(conn)]
        return {
            "folders": folders,
            "watching": runner.watching,
            "ocr": settings.folders_ocr and ocr_installed(),
        }

    @router.get("/api/folders/{folder_id}")
    def api_folder(folder_id: int) -> dict[str, Any]:
        with db() as conn:
            try:
                folder = get_folder(conn, folder_id)
            except FolderError:
                raise HTTPException(404, "Папка не подключена") from None
            payload = folder_payload(conn, folder, runner.status().get(folder_id, {}))
            problems = [
                {k: v for k, v in p.items() if k != "notes"}
                | {"reason": file_reason(p["status"], p["notes"])}
                for p in problem_files(conn, folder_id)
            ]
            return payload | {"problems": problems}

    @router.post("/api/folders/{folder_id}/sync", status_code=202)
    def api_folder_sync(folder_id: int) -> dict[str, Any]:
        with db() as conn:
            try:
                get_folder(conn, folder_id)
            except FolderError:
                raise HTTPException(404, "Папка не подключена") from None
        runner.request_sync(folder_id)
        return {"queued": folder_id}

    return router
