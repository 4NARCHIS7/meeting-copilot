"""Editable IT glossary routes (local mode only)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from meeting_copilot.api.context import AppContext
from meeting_copilot.glossary import (
    GlossaryConflictError,
    GlossaryNotFoundError,
    GlossaryValidationError,
    delete_term,
    ensure_seeded,
    list_terms,
    upsert_term,
)


class TermBody(BaseModel):
    canonical: str
    variants: list[str] = Field(default_factory=list)


class PreviewBody(BaseModel):
    text: str = Field(max_length=10_000)


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    db, settings = ctx.db, ctx.settings

    @router.get("/api/glossary")
    def api_list_glossary() -> dict[str, Any]:
        with db() as conn:
            ensure_seeded(conn, settings.glossary_path)
            return {"terms": list_terms(conn)}

    @router.post("/api/glossary", status_code=201)
    def api_create_glossary(body: TermBody) -> dict[str, Any]:
        try:
            with db() as conn:
                ensure_seeded(conn, settings.glossary_path)
                term = upsert_term(conn, body.canonical, body.variants)
        except GlossaryValidationError as exc:
            raise HTTPException(422, f"Некорректный термин: {exc}") from None
        except GlossaryConflictError as exc:
            raise HTTPException(409, f"Конфликт терминов глоссария: {exc}") from None
        ctx.invalidate_glossary()
        return {"term": term}

    @router.put("/api/glossary/{term_id}")
    def api_update_glossary(term_id: int, body: TermBody) -> dict[str, Any]:
        try:
            with db() as conn:
                ensure_seeded(conn, settings.glossary_path)
                term = upsert_term(conn, body.canonical, body.variants, term_id=term_id)
        except GlossaryNotFoundError:
            raise HTTPException(404, "Термин глоссария не найден") from None
        except GlossaryValidationError as exc:
            raise HTTPException(422, f"Некорректный термин: {exc}") from None
        except GlossaryConflictError as exc:
            raise HTTPException(409, f"Конфликт терминов глоссария: {exc}") from None
        ctx.invalidate_glossary()
        return {"term": term}

    @router.delete("/api/glossary/{term_id}")
    def api_delete_glossary(term_id: int) -> dict[str, Any]:
        with db() as conn:
            ensure_seeded(conn, settings.glossary_path)
            deleted = delete_term(conn, term_id)
        if not deleted:
            raise HTTPException(404, "Термин глоссария не найден")
        ctx.invalidate_glossary()
        return {"deleted": term_id}

    @router.post("/api/glossary/preview")
    def api_preview_glossary(body: PreviewBody) -> dict[str, str]:
        return {"input": body.text, "output": ctx.glossary().apply(body.text)}

    return router
