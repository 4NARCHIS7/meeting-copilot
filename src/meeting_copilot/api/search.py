"""Knowledge-base retrieval debugger route (``POST /api/search``)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from meeting_copilot.api.context import AppContext
from meeting_copilot.kb.embeddings import EmbeddingModelError
from meeting_copilot.kb.search import MAX_QUERY_CHARS, Mode, search_detailed
from meeting_copilot.kb.store import EmbeddingMismatchError, KnowledgeBaseError
from meeting_copilot.ui_text import user_message


class SearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(default=6, ge=1, le=20)
    mode: Mode = Mode.HYBRID
    kind: Literal["all", "meeting", "document"] = "all"


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()

    @router.post("/api/search")
    def api_search(body: SearchBody, request: Request) -> dict[str, Any]:
        scope = ctx.scope_of(request)
        kinds: tuple[str, ...] | None = None if body.kind == "all" else (body.kind,)
        try:
            with ctx.db() as conn:
                result = search_detailed(
                    conn,
                    ctx.models.embedder(),
                    body.query,
                    k=body.k,
                    mode=body.mode,
                    index=ctx.models.index,
                    workspaces=scope.visible,
                    kinds=kinds,
                )
        except EmbeddingMismatchError as exc:
            raise HTTPException(409, user_message(exc)) from None
        except EmbeddingModelError as exc:
            raise HTTPException(503, user_message(exc)) from None
        except KnowledgeBaseError as exc:
            raise HTTPException(422, user_message(exc)) from None
        return {
            "query": body.query,
            "mode": body.mode.value,
            "kind": body.kind,
            "best_vector_score": result.best_vector_score,
            "lexical_coverage": result.lexical_coverage,
            "identifier_match": result.identifier_match,
            "hits": [
                {
                    "chunk_id": h.chunk_id,
                    "score": h.score,
                    "fts_rank": h.fts_rank,
                    "vector_rank": h.vector_rank,
                    "vector_score": h.vector_score,
                    "identifier_match": h.identifier_match,
                    "kind": h.kind,
                    "source_id": h.source_id,
                    "source_title": h.source_title,
                    "source_date": h.source_date,
                    "citation": h.citation,
                    "t_start": h.t_start,
                    "t_end": h.t_end,
                    "page": h.page,
                    "section": h.section,
                    "document_kind": h.document_kind,
                    "text": h.text,
                }
                for h in result.hits
            ],
        }

    return router
