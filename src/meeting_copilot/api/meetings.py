"""Meetings: the archive, one meeting, its summary and re-indexing, audio uploads and
their transcription jobs."""

from __future__ import annotations

import json
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from meeting_copilot.agents.github_issues import rename_in_drafts
from meeting_copilot.api.context import (
    DEMO_FULL,
    MEETINGS_FULL,
    AppContext,
    save_limited,
    upload_name,
)
from meeting_copilot.audio import Channel
from meeting_copilot.constants import MAX_SPEAKER_CHARS, MAX_TITLE_CHARS, MIB
from meeting_copilot.db import read_snapshot
from meeting_copilot.demo.sandbox import visitors_chunks
from meeting_copilot.glossary import Glossary
from meeting_copilot.jobs import UPLOADS_DIR, Job
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.kb.store import KnowledgeBaseError, NotFoundError, reindex_meeting
from meeting_copilot.live import summary_payload
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.rag.summary import (
    MeetingSummary,
    SummaryBudgetError,
    rename_in_summary,
    stored_summary,
    summarize_meeting,
)
from meeting_copilot.transcripts import (
    CHANNEL_LABELS,
    StoredSegment,
    format_timestamp,
    load_segments,
    meeting_cards,
    meeting_count,
    meetings_for,
    rename_speaker,
    save_meeting,
    transcribe_tracks,
    with_speaker_named,
)
from meeting_copilot.ui_text import UserError, user_message
from meeting_copilot.workspace import SHARED, Scope

AUDIO_SUFFIXES = frozenset({".wav", ".m4a", ".mp3", ".ogg", ".opus", ".flac", ".aac", ".webm"})


NOT_ONE_PERSON = "Эти реплики без номера могли сказать разные люди, общее имя им не дать"


class SpeakerBody(BaseModel):
    channel: Literal["them", "mixed"]  # "me" is the user
    speaker: str | None = Field(max_length=100)  # as the meeting has it; None: the only one
    name: str = Field(max_length=200)


def _speaker_name(raw: str) -> str:
    """A name a transcript line can carry, «Собеседник (Олег): …», and be read back."""
    name = " ".join(raw.split())
    if not name:
        raise HTTPException(422, "Введите имя")
    if len(name) > MAX_SPEAKER_CHARS:
        raise HTTPException(422, f"Имя длиннее {MAX_SPEAKER_CHARS} символов")
    if name.isdecimal() or any(ch in "()[]:" for ch in name):
        raise HTTPException(422, "Имя не может быть числом, скобки и двоеточие в нём нельзя")
    return name


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _quote_block(text: str) -> str:
    lines = redact_secrets(text).splitlines() or [""]
    first = f"  > «{lines[0]}"
    if len(lines) == 1:
        return f"{first}»"
    rest = [f"  > {line}" for line in lines[1:-1]]
    last = f"  > {lines[-1]}»"
    return "\n".join([first, *rest, last])


def _format_meeting_markdown(
    row: Any,
    segments: list[StoredSegment],
    summary: MeetingSummary | None,
) -> str:
    title = redact_secrets(row["title"])
    started_at = row["started_at"] or ""
    date_part = started_at[:10] if len(started_at) >= 10 else ""
    duration_s = row["duration_s"]
    frontmatter = "\n".join(
        [
            "---",
            f"id: {row['id']}",
            f"title: {_yaml_scalar(title)}",
            f"date: {date_part or _yaml_scalar('')}",
            f"started_at: {_yaml_scalar(started_at)}",
            f"duration_s: {_yaml_scalar(duration_s)}",
            f"source: {_yaml_scalar(row['source'])}",
            f"stt_engine: {_yaml_scalar(row['stt_engine'])}",
            f"language: {_yaml_scalar(row['language'])}",
            "tags: [meeting-copilot]",
            "---",
        ]
    )
    sections: list[str] = [frontmatter, f"# {title}"]
    if summary is not None:
        points = [f"- {redact_secrets(p)}" for p in summary.points] or ["- нет"]
        if summary.truncated:
            points += ["", "> Саммари неполное: части решений и задач может не быть."]
        if summary.read_from is not None:
            start = format_timestamp(summary.read_from)
            points += ["", f"> Саммари составлено с [{start}]: начало встречи в него не вошло."]
        sections.append("## Саммари\n\n" + "\n".join(points))

        decisions = [
            f"- [{d.timestamp}] {redact_secrets(d.text)}\n{_quote_block(d.quote)}"
            for d in summary.decisions
        ] or ["- нет"]
        sections.append("## Решения\n\n" + "\n".join(decisions))

        tasks = []
        for item in summary.action_items:
            owner = redact_secrets(item.owner) if item.owner else "не назначен"
            due = f" (срок: {redact_secrets(item.due)})" if item.due else ""
            tasks.append(
                f"- [ ] [{item.timestamp}] **{owner}** — {redact_secrets(item.text)}{due}\n"
                f"{_quote_block(item.quote)}"
            )
        sections.append("## Задачи\n\n" + "\n".join(tasks or ["- нет"]))

    transcript_lines = []
    for seg in segments:
        who = redact_secrets(seg.who)
        transcript_lines.append(
            f"[{format_timestamp(seg.t_start)}] **{who}**: {redact_secrets(seg.text)}"
        )
    transcript_body = "\n\n".join(transcript_lines) if transcript_lines else "_Транскрипт пуст._"
    sections.append(f"## Транскрипт\n\n{transcript_body}")
    return "\n\n".join(sections) + "\n"


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    settings, demo, models, jobs, db = ctx.settings, ctx.demo, ctx.models, ctx.jobs, ctx.db
    scope_of, owned_row, require_change = ctx.scope_of, ctx.owned_row, ctx.require_change
    glossary, upload_slot, ingest_lock = ctx.glossary, ctx.upload_slot, ctx.ingest_lock
    delete_owned = ctx.delete_owned

    def meeting_payload(row, scope: Scope) -> dict[str, Any]:
        keys = ("id", "title", "started_at", "duration_s", "source_name", "stt_engine", "language")
        present = set(row.keys())
        return {k: row[k] for k in keys if k in present} | {
            "shared": row["workspace"] == SHARED,
            "editable": scope.can_change(row["workspace"]),
        }

    @router.get("/api/meetings")
    def list_meetings(request: Request, cards: bool = False) -> dict[str, Any]:
        """``cards``: also what the archive page draws, ``headline`` (the summary's first
        point) and ``voices`` (who spoke when, see ``voice_cells``)."""
        scope = scope_of(request)
        with db() as conn, read_snapshot(conn):
            rows = meetings_for(conn, scope)
            drawn = meeting_cards(conn, scope) if cards else {}
        meetings = []
        for r in rows:
            meeting = meeting_payload(r, scope)
            meeting |= {"segments": r["segments"], "has_summary": bool(r["has_summary"])}
            if cards:
                meeting["headline"], meeting["voices"] = drawn[r["id"]]
            meetings.append(meeting)
        return {"meetings": meetings}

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

    @router.get("/api/meetings/{meeting_id}/export")
    def export_meeting(
        meeting_id: int,
        request: Request,
        format: Literal["md"] = "md",
    ) -> Response:
        _ = format
        scope = scope_of(request)
        with db() as conn, read_snapshot(conn):
            row = owned_row(conn, "meetings", meeting_id, scope, "Встреча")
            segments = load_segments(conn, meeting_id)
            summary = stored_summary(conn, meeting_id)
        md = _format_meeting_markdown(row, segments, summary)
        return Response(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="meeting-{meeting_id}.md"'},
        )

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

    @router.post("/api/meetings/{meeting_id}/speakers")
    def name_speaker(meeting_id: int, body: SpeakerBody, request: Request) -> dict[str, Any]:
        """Who a voice is: its phrases, the summary, the unedited issue drafts and the search
        get the name. Two voices of one person become one when both get the same name."""
        scope = scope_of(request)
        channel, name = Channel(body.channel), _speaker_name(body.name)

        def rename(text: str) -> str:
            return with_speaker_named(text, channel, body.speaker, name)

        with db() as conn:
            workspace = owned_row(conn, "meetings", meeting_id, scope, "Встреча")["workspace"]
            require_change(scope, workspace)
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                said = {(s.channel, s.speaker) for s in load_segments(conn, meeting_id)}
                if body.speaker is None and any(ch is channel and who for ch, who in said):
                    raise HTTPException(409, NOT_ONE_PERSON)
                phrases = rename_speaker(
                    conn, meeting_id, channel, body.speaker, name, workspace=workspace
                )
                if not phrases:
                    raise HTTPException(404, "Такого участника во встрече нет")
                rename_in_summary(conn, meeting_id, rename)
                rename_in_drafts(conn, meeting_id, rename)
        index_again(meeting_id, workspace)
        return {"phrases": phrases}

    def index_again(meeting_id: int, workspace: str, glossary: Glossary | None = None) -> int:
        try:
            with db() as conn:
                return reindex_meeting(
                    conn, models.embedder(), meeting_id, glossary=glossary, workspace=workspace
                )
        except NotFoundError:
            raise HTTPException(404, "Встреча не найдена") from None
        except KnowledgeBaseError as exc:
            raise HTTPException(409, user_message(exc)) from None

    @router.post("/api/meetings/{meeting_id}/reindex")
    def reindex(meeting_id: int, request: Request, apply_glossary: bool = False) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn:
            workspace = owned_row(conn, "meetings", meeting_id, scope, "Встреча")["workspace"]
            require_change(scope, workspace)
        chunks = index_again(meeting_id, workspace, glossary() if apply_glossary else None)
        return {"meeting_id": meeting_id, "chunks": chunks}

    def meetings_full(conn, workspace: str) -> bool:
        return meeting_count(conn, workspace) >= settings.demo_max_documents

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
                    tracks,
                    engine,
                    language=settings.stt_language,
                    glossary=glossary(),
                    speakers=models.speakers(),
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
