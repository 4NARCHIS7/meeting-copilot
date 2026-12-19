"""Documents of the knowledge base: list, read, upload, delete."""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from meeting_copilot.api.context import DEMO_FULL, AppContext, save_limited, upload_name
from meeting_copilot.constants import MIB
from meeting_copilot.db import read_snapshot
from meeting_copilot.kb.store import (
    KnowledgeBaseError,
    PreparedDocument,
    QuotaError,
    prepare_document,
    store_document,
    stored_embedding_model,
)
from meeting_copilot.ui_text import user_message
from meeting_copilot.workspace import SHARED, Scope

INGEST_WAIT_S = 60.0  # demo: one document is embedded at a time, the others wait this long


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    settings, demo, models, db = ctx.settings, ctx.demo, ctx.models, ctx.db
    scope_of, owned_row, delete_owned = ctx.scope_of, ctx.owned_row, ctx.delete_owned
    upload_slot, ingest_lock = ctx.upload_slot, ctx.ingest_lock
    visitors_chunks = ctx.visitors_chunks
    upload_extractor, upload_suffixes = ctx.upload_extractor, ctx.upload_suffixes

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

    @router.get("/api/documents")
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

    @router.get("/api/documents/{document_id}")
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
                save_limited(file, path, max_bytes)
            finally:
                file.file.close()  # the request's own copy: free its space in /tmp now
            try:
                return prepare_document(
                    path, max_bytes=max_bytes, name=name, extractor=upload_extractor
                )
            except KnowledgeBaseError as exc:
                raise HTTPException(422, user_message(exc)) from None

    @router.post("/api/documents")
    def upload_document(request: Request, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        scope = scope_of(request)
        name = upload_name(file.filename)
        if Path(name).suffix.lower() not in upload_suffixes:
            raise HTTPException(415, f"Поддерживаются {', '.join(sorted(upload_suffixes))}")
        if demo:  # early answer for a full sandbox, before reading the body and waiting
            with db() as conn:
                sandbox_room(conn, scope.own)
        with upload_slot(request):
            doc = read_document(file, name, settings.max_document_mb * MIB)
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
                raise HTTPException(422, user_message(exc)) from None
            finally:
                if demo:
                    ingest_lock.release()
        return {"document": asdict(result)}

    @router.delete("/api/documents/{document_id}")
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

    return router
