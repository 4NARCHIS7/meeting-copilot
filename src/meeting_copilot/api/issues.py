"""Post-call HITL GitHub Issues routes (local mode only)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from meeting_copilot.agents.action_items import action_items_from_db
from meeting_copilot.agents.github_issues import (
    ALLOWED_STATUSES,
    GitHubIssueError,
    IssueConflictError,
    confirm_and_create,
    generate_drafts,
    get_issue,
    list_issues,
    rollback_issue,
    update_draft,
)
from meeting_copilot.api.context import AppContext
from meeting_copilot.constants import MAX_ISSUE_TITLE_CHARS, MAX_REASON_CHARS
from meeting_copilot.db import read_snapshot
from meeting_copilot.kb.store import NotFoundError

ACTION_ITEM_STATUSES = ALLOWED_STATUSES | {"untracked"}


class IssueUpdateBody(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=MAX_ISSUE_TITLE_CHARS)
    body: str | None = None
    labels: list[str] | None = None
    repo: str | None = None


class IssueConfirmBody(BaseModel):
    confirm: bool = False


class IssueRollbackBody(BaseModel):
    confirm: bool = False
    reason: str = Field(default="", max_length=MAX_REASON_CHARS)


def _github_configured(ctx: AppContext) -> bool:
    token = ctx.settings.github_token
    return bool(token is not None and token.get_secret_value().strip())


def _safe_github_detail(exc: GitHubIssueError, ctx: AppContext) -> str:
    msg = str(exc)
    token = ctx.settings.github_token.get_secret_value() if ctx.settings.github_token else ""
    if token and token in msg:
        msg = msg.replace(token, "[REDACTED]")
    return f"Ошибка GitHub: {msg}"


def routes(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    if ctx.demo:
        return router

    settings, db = ctx.settings, ctx.db
    scope_of, owned_row, require_change = ctx.scope_of, ctx.owned_row, ctx.require_change

    def _require_owned_issue(conn, issue_id: int, request: Request) -> dict[str, Any]:
        issue = get_issue(conn, issue_id)
        scope = scope_of(request)
        row = owned_row(conn, "meetings", int(issue["meeting_id"]), scope, "Встреча")
        require_change(scope, row["workspace"])
        return issue

    @router.get("/api/action-items")
    def get_action_items(
        request: Request,
        meeting_id: int | None = None,
        status: str | None = None,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        if status is not None and status not in ACTION_ITEM_STATUSES:
            raise HTTPException(422, "Некорректный статус задачи")
        scope = scope_of(request)
        with db() as conn, read_snapshot(conn):
            return action_items_from_db(
                conn,
                meeting_id=meeting_id,
                status=status,
                limit=limit,
                workspaces=scope.visible,
            )

    @router.get("/api/meetings/{meeting_id}/issues")
    def get_meeting_issues(meeting_id: int, request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn, read_snapshot(conn):
            owned_row(conn, "meetings", meeting_id, scope, "Встреча")
            issues_list = list_issues(conn, meeting_id=meeting_id)
        return {
            "issues": issues_list,
            "github_configured": _github_configured(ctx),
            "default_repo": settings.github_repo,
        }

    @router.post("/api/meetings/{meeting_id}/issues/drafts")
    def create_drafts(meeting_id: int, request: Request) -> dict[str, Any]:
        scope = scope_of(request)
        with db() as conn:
            row = owned_row(conn, "meetings", meeting_id, scope, "Встреча")
            require_change(scope, row["workspace"])
            try:
                drafts, skipped = generate_drafts(conn, meeting_id, settings)
            except NotFoundError:
                raise HTTPException(404, "Встреча не найдена") from None
            except ValueError:
                raise HTTPException(
                    422, "У встречи ещё нет саммари для подготовки черновиков"
                ) from None
        # Tasks whose quotes are not in the transcript (any more) get no draft, and the user is
        # told how many: a new summary quotes it as it is now.
        return {"issues": drafts, "skipped": skipped}

    @router.patch("/api/issues/{issue_id}")
    def patch_issue(issue_id: int, body: IssueUpdateBody, request: Request) -> dict[str, Any]:
        with db() as conn:
            try:
                _require_owned_issue(conn, issue_id, request)
                updated = update_draft(
                    conn,
                    issue_id,
                    title=body.title,
                    body=body.body,
                    labels=body.labels,
                    repo=body.repo,
                )
            except NotFoundError:
                raise HTTPException(404, "Черновик задачи не найден") from None
            except IssueConflictError:
                raise HTTPException(
                    409, "Редактировать можно только черновик или задачу с ошибкой"
                ) from None
            except ValueError as exc:
                raise HTTPException(422, f"Некорректные данные задачи: {exc}") from None
        return {"issue": updated}

    @router.post("/api/issues/{issue_id}/confirm")
    def confirm_issue(issue_id: int, body: IssueConfirmBody, request: Request) -> dict[str, Any]:
        if body.confirm is not True:
            raise HTTPException(422, "Требуется явное подтверждение (confirm: true)")
        client = getattr(request.app.state, "github_client", None)
        with db() as conn:
            try:
                _require_owned_issue(conn, issue_id, request)
                result = confirm_and_create(
                    conn, issue_id, settings, confirm=body.confirm, client=client
                )
            except NotFoundError:
                raise HTTPException(404, "Черновик задачи не найден") from None
            except IssueConflictError:
                raise HTTPException(409, "Задача сейчас создаётся или уже была отозвана") from None
            except ValueError as exc:
                raise HTTPException(422, f"Некорректные данные задачи: {exc}") from None
            except GitHubIssueError as exc:
                raise HTTPException(exc.status_code, _safe_github_detail(exc, ctx)) from None
        return {"issue": result["issue"], "already_created": result["already_created"]}

    @router.post("/api/issues/{issue_id}/rollback")
    def post_rollback_issue(
        issue_id: int, body: IssueRollbackBody, request: Request
    ) -> dict[str, Any]:
        if body.confirm is not True:
            raise HTTPException(422, "Требуется явное подтверждение (confirm: true)")
        client = getattr(request.app.state, "github_client", None)
        with db() as conn:
            try:
                _require_owned_issue(conn, issue_id, request)
                result = rollback_issue(
                    conn,
                    issue_id,
                    settings,
                    confirm=body.confirm,
                    reason=body.reason,
                    client=client,
                )
            except NotFoundError:
                raise HTTPException(404, "Черновик задачи не найден") from None
            except IssueConflictError:
                raise HTTPException(
                    409, "Отозвать можно только уже созданный GitHub Issue"
                ) from None
            except ValueError as exc:
                raise HTTPException(422, f"Некорректные данные: {exc}") from None
            except GitHubIssueError as exc:
                raise HTTPException(exc.status_code, _safe_github_detail(exc, ctx)) from None
        return {"issue": result["issue"], "already_rolled_back": result["already_rolled_back"]}

    return router
