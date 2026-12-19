"""Meetings: the archive, one meeting, its summary and re-indexing, audio uploads and
their transcription jobs."""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from meeting_copilot.api.context import (
    DEMO_FULL,
    MEETINGS_FULL,
    AppContext,
    save_limited,
    upload_name,
)
from meeting_copilot.constants import MAX_TITLE_CHARS, MIB
from meeting_copilot.db import read_snapshot
from meeting_copilot.jobs import UPLOADS_DIR, Job
from meeting_copilot.kb.store import KnowledgeBaseError, NotFoundError, reindex_meeting
from meeting_copilot.live import summary_payload
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.rag.summary import SummaryBudgetError, stored_summary, summarize_meeting
from meeting_copilot.transcripts import (
    CHANNEL_LABELS,
    format_timestamp,
    load_segments,
    save_meeting,
    transcribe_tracks,
)
from meeting_copilot.ui_text import UserError, user_message
from meeting_copilot.workspace import SHARED, Scope

AUDIO_SUFFIXES = frozenset({".wav", ".m4a", ".mp3", ".ogg", ".opus", ".flac", ".aac", ".webm"})


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    settings, demo, models, jobs, db = ctx.settings, ctx.demo, ctx.models, ctx.jobs, ctx.db
    scope_of, owned_row, require_change = ctx.scope_of, ctx.owned_row, ctx.require_change
    glossary, upload_slot, ingest_lock = ctx.glossary, ctx.upload_slot, ctx.ingest_lock
    delete_owned, visitors_chunks = ctx.delete_owned, ctx.visitors_chunks

    def meeting_payload(row, scope: Scope) -> dict[str, Any]:
        keys = ("id", "title", "started_at", "duration_s", "source_name", "stt_engine", "language")
        present = set(row.keys())
        return {k: row[k] for k in keys if k in present} | {
            "shared": row["workspace"] == SHARED,
            "editable": scope.can_change(row["workspace"]),
        }

    @router.get("/api/meetings")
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

    @router.get("/api/meetings/{meeting_id}")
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

    @router.delete("/api/meetings/{meeting_id}")
    def delete_meeting(meeting_id: int, request: Request) -> dict[str, Any]:
        delete_owned("meetings", meeting_id, scope_of(request), "Встреча")
        return {"deleted": meeting_id}

    @router.post("/api/meetings/{meeting_id}/summary")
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
            raise HTTPException(429, user_message(exc)) from None
        except LLMError as exc:
            raise HTTPException(502, user_message(exc)) from None
        return {"summary": summary_payload(summary)}

    @router.post("/api/meetings/{meeting_id}/reindex")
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
        except NotFoundError:
            raise HTTPException(404, "Встреча не найдена") from None
        except KnowledgeBaseError as exc:
            raise HTTPException(409, user_message(exc)) from None
        return {"meeting_id": meeting_id, "chunks": chunks}

    def meetings_full(conn, workspace: str) -> bool:
        own = conn.execute(
            "SELECT COUNT(*) FROM meetings WHERE workspace = ?", (workspace,)
        ).fetchone()[0]
        return own >= settings.demo_max_documents

    @router.post("/api/meetings/upload")
    def upload_audio(
        request: Request,
        file: Annotated[UploadFile, File()],
        title: Annotated[str, Form(max_length=MAX_TITLE_CHARS)] = "",
        split_stereo: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        scope = scope_of(request)
        if demo:
            if not settings.demo_audio_upload:
                raise HTTPException(403, "В демо загрузка аудио отключена")
            with db() as conn:
                if meetings_full(conn, scope.own):  # early answer; checked again in the job
                    raise HTTPException(429, MEETINGS_FULL)
        name = upload_name(file.filename)
        suffix = Path(name).suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            raise HTTPException(415, f"Нужен аудиофайл: {', '.join(sorted(AUDIO_SUFFIXES))}")
        uploads = settings.data_dir / UPLOADS_DIR
        uploads.mkdir(parents=True, exist_ok=True)
        stored = uploads / f"{uuid.uuid4().hex}{suffix}"
        with upload_slot(request):
            try:
                save_limited(file, stored, settings.max_audio_mb * MIB)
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
                        raise UserError(MEETINGS_FULL)  # the job's message
                    if demo and visitors_chunks(conn) >= settings.demo_max_total_chunks:
                        raise UserError(DEMO_FULL)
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

    @router.get("/api/jobs")
    def list_jobs(request: Request) -> dict[str, Any]:
        owner = scope_of(request).own if demo else None
        return {"jobs": [j.info() for j in jobs.list(owner)]}

    @router.get("/api/jobs/{job_id}")
    def get_job(job_id: str, request: Request) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None or (demo and job.owner != scope_of(request).own):
            raise HTTPException(404, "Задача не найдена")
        return {"job": job.info()}

    return router
