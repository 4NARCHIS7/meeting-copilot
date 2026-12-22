"""Questions to the knowledge base, or to one meeting, answered as a stream of Server-Sent
Events."""

from __future__ import annotations

import logging
from collections.abc import Iterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from meeting_copilot.api.context import AppContext, sse
from meeting_copilot.constants import MAX_QUESTION_CHARS
from meeting_copilot.demo import cache
from meeting_copilot.demo.limits import give_back_quota, take_quota
from meeting_copilot.kb.chunking import transcript_line
from meeting_copilot.kb.embeddings import EmbeddingModelError
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.kb.search import SearchHit
from meeting_copilot.kb.store import KnowledgeBaseError
from meeting_copilot.rag.answer import AskEvent, ask, ask_meeting, refusal
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.rag.prompt import LIVE_SOURCE_TITLE
from meeting_copilot.ui_text import INTERNAL, llm_failed, user_message

log = logging.getLogger("meeting_copilot.api")

MAX_ROW_ID = 2**63 - 1  # what SQLite can look up
IP_QUESTION_FACTOR = 3  # one address may ask for several visitors (an office behind NAT)


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    live_session_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{6,40}$")
    # Answer from this meeting of the archive only.
    meeting_id: int | None = Field(default=None, ge=1, le=MAX_ROW_ID)

    @model_validator(mode="after")
    def _one_place(self) -> AskBody:
        if self.live_session_id and self.meeting_id:
            raise ValueError("live_session_id and meeting_id exclude each other")
        return self


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    settings, demo, models, db = ctx.settings, ctx.demo, ctx.models, ctx.db
    scope_of, client_ip, own_session = ctx.scope_of, ctx.client_ip, ctx.own_session
    open_stream, stream_response, owned_row = ctx.open_stream, ctx.stream_response, ctx.owned_row

    @router.post("/api/ask")
    def api_ask(body: AskBody, request: Request) -> StreamingResponse:
        scope = scope_of(request)
        meeting_id = body.meeting_id
        if meeting_id is not None:
            with db() as conn:
                owned_row(conn, "meetings", meeting_id, scope, "Встреча")  # else 404
        context: list[SearchHit] = []
        if body.live_session_id:
            session = own_session(request, body.live_session_id)
            window = session.context_window()
            if window:
                context.append(
                    SearchHit(
                        chunk_id=0,
                        score=1.0,
                        text=redact_secrets("\n".join(transcript_line(s) for s in window)),
                        kind="live",
                        source_id=session.meeting_id or 0,
                        source_title=f"{LIVE_SOURCE_TITLE} «{session.title}»",
                        source_date=None,
                        t_start=window[0].t_start,
                        t_end=window[-1].t_end,
                        page=None,
                        section=None,
                        fts_rank=None,
                        vector_rank=None,
                        vector_score=None,
                    )
                )

        ip = client_ip(request)
        cached: list[AskEvent] | None = None
        # Example questions: the stored answer, free and instant. It is about the archive, so
        # the same words asked about a call or a meeting go to the model.
        if demo and not context and meeting_id is None:
            with db() as conn:
                cached = cache.cached_answer(conn, body.question)
        stream_key = open_stream(request)

        quotas = [
            (f"v:{scope.own}", settings.demo_questions_per_day),
            (f"ip:{ip}", settings.demo_questions_per_day * IP_QUESTION_FACTOR),
        ]

        def events() -> Iterator[str]:
            if cached is not None:
                for event in cached:
                    yield sse(event.type, event.data)
                return
            taken = False  # a question of the visitor's daily quota, given back if unused
            try:
                with db() as conn:
                    if demo:
                        if not take_quota(conn, quotas):
                            event = refusal("visitor_limit", about_meeting=bool(meeting_id))
                            yield sse(event.type, event.data)
                            return
                        taken = True
                    llm = models.llm()
                    if meeting_id is not None:
                        answer = ask_meeting(
                            conn,
                            models.embedder,
                            llm,
                            body.question,
                            meeting_id,
                            settings,
                            index=models.index,
                            workspaces=scope.visible,
                        )
                    else:
                        answer = ask(
                            conn,
                            models.embedder(),
                            llm,
                            body.question,
                            settings,
                            index=models.index,
                            context_hits=context,
                            workspaces=scope.visible,
                        )
                    for event in answer:
                        if taken and event.spent_nothing:
                            give_back_quota(conn, quotas)
                            taken = False
                        data = event.data
                        if event.type == "error":  # the provider's failure, in English
                            data = {"message": llm_failed(data["message"])}
                        yield sse(event.type, data)
            # e.g. no key, or an index built by another search model: the language model was
            # never called, and the user can fix it.
            except (LLMError, KnowledgeBaseError, EmbeddingModelError) as exc:
                if taken:
                    with db() as conn:
                        give_back_quota(conn, quotas)
                yield sse("error", {"message": user_message(exc)})
            except Exception:  # never leak internals (paths, SQL) to the client
                log.exception("ask failed")
                yield sse("error", {"message": INTERNAL})

        return stream_response(events(), stream_key)

    return router
