"""Post-call HITL agent: convert meeting action items into GitHub Issues.

GitHub Issues only (no other trackers). Enforces quote re-verification via
``rag.summary._locate``, secret scrubbing via ``kb.redact.redact_secrets``,
draft preview/editing, explicit user confirmation, atomic ``creating`` claims,
SQLite idempotency, and safe rollback.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx

from meeting_copilot.agents.action_items import (
    compute_task_key,
    format_timestamp,
    normalize_text,
)
from meeting_copilot.config import Settings
from meeting_copilot.constants import MAX_ISSUE_TITLE_CHARS
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.kb.store import NotFoundError
from meeting_copilot.rag.summary import _locate, stored_summary
from meeting_copilot.transcripts import load_segments

log = logging.getLogger("meeting_copilot.agents.github_issues")

REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
HTTP_URL_RE = re.compile(r"^https?://")
ALLOWED_STATUSES = frozenset({"draft", "creating", "created", "rolled_back", "failed"})
EDITABLE_STATUSES = frozenset({"draft", "failed"})
GITHUB_API_VERSION = "2022-11-28"


class GitHubIssueError(RuntimeError):
    """Raised when GitHub configuration or API calls fail (never exposes tokens)."""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class IssueConflictError(RuntimeError):
    """Raised on invalid state transitions (e.g. editing/confirming a locked/created issue)."""


@dataclass
class _LockSlot:
    lock: threading.Lock
    waiters: int = 0


_ISSUE_LOCKS_GUARD = threading.Lock()
_ISSUE_LOCKS: dict[int, _LockSlot] = {}


@contextmanager
def _issue_lock(issue_id: int) -> Iterator[None]:
    """Per-issue in-process lock, cleaned up as soon as no thread is waiting."""
    with _ISSUE_LOCKS_GUARD:
        slot = _ISSUE_LOCKS.get(issue_id)
        if slot is None:
            slot = _LockSlot(threading.Lock())
            _ISSUE_LOCKS[issue_id] = slot
        slot.waiters += 1
    try:
        with slot.lock:
            yield
    finally:
        with _ISSUE_LOCKS_GUARD:
            slot.waiters -= 1
            if slot.waiters == 0 and _ISSUE_LOCKS.get(issue_id) is slot:
                _ISSUE_LOCKS.pop(issue_id, None)


def parse_labels(raw: str | Sequence[str] | None) -> list[str]:
    """Normalize comma-separated string or label sequence into unique non-empty labels."""
    if raw is None:
        return []
    parts = raw.split(",") if isinstance(raw, str) else list(raw)
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        cleaned = redact_secrets(str(part)).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def validate_repo(repo: str) -> str:
    """Validate ``owner/repo`` format; raise ``ValueError`` otherwise."""
    cleaned = repo.strip()
    if not REPO_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid GitHub repository {cleaned!r}; expected 'owner/repo' format.")
    return cleaned


def _clip_title(text: str, limit: int = MAX_ISSUE_TITLE_CHARS) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def _sanitize_error(message: str, token: str | None = None) -> str:
    """Ensure error messages never contain the GitHub token or other secrets."""
    sanitized = message
    if token:
        sanitized = sanitized.replace(token, "[REDACTED]")
    return redact_secrets(sanitized)[:500]


def _token_value(settings: Settings) -> str:
    if settings.github_token is None:
        raise GitHubIssueError(
            "GitHub token is not configured (set MC_GITHUB_TOKEN).", status_code=422
        )
    token = settings.github_token.get_secret_value().strip()
    if not token:
        raise GitHubIssueError("GitHub token is empty (set MC_GITHUB_TOKEN).", status_code=422)
    return token


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
    }


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "meeting_id": int(row["meeting_id"]),
        "task_key": str(row["task_key"]),
        "item_index": int(row["item_index"]),
        "title": str(row["title"]),
        "body": str(row["body"]),
        "labels": json.loads(row["labels"]),
        "repo": str(row["repo"]),
        "status": str(row["status"]),
        "issue_number": int(row["issue_number"]) if row["issue_number"] is not None else None,
        "issue_url": str(row["issue_url"]) if row["issue_url"] is not None else None,
        "error_message": str(row["error_message"]) if row["error_message"] is not None else None,
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def get_issue(conn: sqlite3.Connection, issue_id: int) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM action_item_issues WHERE id = ?", (issue_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"Issue draft #{issue_id} not found")
    return _row_to_dict(row)


def list_issues(
    conn: sqlite3.Connection,
    *,
    meeting_id: int | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    if status is not None and status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid issue status: {status!r}")
    clauses: list[str] = []
    params: list[Any] = []
    if meeting_id is not None:
        clauses.append("meeting_id = ?")
        params.append(int(meeting_id))
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"SELECT * FROM action_item_issues{where} ORDER BY meeting_id DESC, item_index ASC, id ASC",  # noqa: S608
        params,
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def _format_draft_body(
    *,
    text: str,
    owner: str | None,
    due: str | None,
    meeting_title: str,
    meeting_date: str,
    timestamp: str,
    quote: str,
) -> str:
    lines = [
        f"**Задача:** {text}",
        "",
        f"- **Ответственный:** {owner or 'не назначен'}",
        f"- **Срок:** {due or 'не указан'}",
        f"- **Встреча:** {meeting_title} ({meeting_date})",
        f"- **Таймкод:** [{timestamp}]",
        "",
        f"> «{quote}»",
    ]
    return redact_secrets("\n".join(lines))


def generate_drafts(
    conn: sqlite3.Connection, meeting_id: int, settings: Settings
) -> list[dict[str, Any]]:
    """Create non-clobbering GitHub Issue drafts from a meeting's verified action items."""
    meeting = conn.execute(
        "SELECT id, title, started_at FROM meetings WHERE id = ?", (meeting_id,)
    ).fetchone()
    if meeting is None:
        raise NotFoundError(f"Meeting #{meeting_id} not found")
    summary = stored_summary(conn, meeting_id)
    if summary is None:
        raise ValueError(f"Meeting #{meeting_id} has no summary yet")
    segments = load_segments(conn, meeting_id)

    default_repo = settings.github_repo or ""
    if default_repo:
        default_repo = validate_repo(default_repo)
    labels_json = json.dumps(parse_labels(settings.github_default_labels), ensure_ascii=False)
    meeting_title = redact_secrets(str(meeting["title"])).strip()
    meeting_date = str(meeting["started_at"])[:10]

    seen: dict[tuple[float, str, str], int] = {}
    rows_to_insert: list[tuple[Any, ...]] = []
    for item_index, item in enumerate(summary.action_items):
        base = (
            round(float(item.t_start), 3),
            normalize_text(item.quote),
            normalize_text(item.text),
        )
        occ = seen.get(base, 0)
        seen[base] = occ + 1
        task_key = compute_task_key(meeting_id, item.t_start, item.quote, item.text, occ)

        located_t = _locate(item.quote, segments)
        if located_t is None:
            scrubbed_quote = redact_secrets(item.quote)
            if scrubbed_quote != item.quote:
                located_t = _locate(scrubbed_quote, segments)
        if located_t is None:
            log.info(
                "Skipping unverified action item %d on meeting %d (quote not located)",
                item_index,
                meeting_id,
            )
            continue

        clean_text = redact_secrets(item.text).strip()
        clean_owner = redact_secrets(item.owner).strip() if item.owner else None
        clean_due = redact_secrets(item.due).strip() if item.due else None
        clean_quote = redact_secrets(item.quote).strip()

        raw_title = f"[{clean_owner}] {clean_text}" if clean_owner else clean_text
        title = redact_secrets(_clip_title(raw_title, MAX_ISSUE_TITLE_CHARS))
        body = _format_draft_body(
            text=clean_text,
            owner=clean_owner,
            due=clean_due,
            meeting_title=meeting_title,
            meeting_date=meeting_date,
            timestamp=format_timestamp(located_t),
            quote=clean_quote,
        )
        rows_to_insert.append(
            (meeting_id, task_key, item_index, title, body, labels_json, default_repo, "draft")
        )

    if rows_to_insert:
        with conn:
            conn.executemany(
                "INSERT INTO action_item_issues"
                " (meeting_id, task_key, item_index, title, body, labels, repo, status)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (task_key) DO NOTHING",
                rows_to_insert,
            )

    return list_issues(conn, meeting_id=meeting_id)


def update_draft(
    conn: sqlite3.Connection,
    issue_id: int,
    *,
    title: str | None = None,
    body: str | None = None,
    labels: Sequence[str] | str | None = None,
    repo: str | None = None,
) -> dict[str, Any]:
    """Edit a draft/failed issue before confirmation."""
    with _issue_lock(issue_id), conn:
        row = conn.execute("SELECT * FROM action_item_issues WHERE id = ?", (issue_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"Issue draft #{issue_id} not found")
        if row["status"] not in EDITABLE_STATUSES:
            raise IssueConflictError(f"Cannot edit issue #{issue_id} in status {row['status']!r}")

        updates: list[str] = []
        params: list[Any] = []
        if title is not None:
            clean_title = redact_secrets(" ".join(title.split()))
            if not clean_title:
                raise ValueError("Issue title must not be empty.")
            if len(clean_title) > MAX_ISSUE_TITLE_CHARS:
                raise ValueError(f"Issue title must be at most {MAX_ISSUE_TITLE_CHARS} characters.")
            updates.append("title = ?")
            params.append(clean_title)
        if body is not None:
            updates.append("body = ?")
            params.append(redact_secrets(body))
        if labels is not None:
            updates.append("labels = ?")
            params.append(json.dumps(parse_labels(labels), ensure_ascii=False))
        if repo is not None:
            updates.append("repo = ?")
            params.append(validate_repo(repo))

        if updates:
            updates.append("updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')")
            params.append(issue_id)
            cur = conn.execute(
                f"UPDATE action_item_issues SET {', '.join(updates)}"  # noqa: S608
                " WHERE id = ? AND status IN ('draft', 'failed')",
                params,
            )
            if cur.rowcount != 1:
                raise IssueConflictError(f"Issue #{issue_id} changed state concurrently")

    return get_issue(conn, issue_id)


def _github_error_detail(response: httpx.Response, token: str) -> str:
    detail = f"HTTP {response.status_code}"
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("message"):
            detail = f"GitHub API {response.status_code}: {payload['message']}"
    except ValueError:
        text = response.text.strip()
        if text:
            detail = f"GitHub API {response.status_code}: {text[:200]}"
    return _sanitize_error(detail, token)


# Every issue body ends with this hidden line. A retry finds an issue that GitHub made although
# the answer never came back (a timeout, the server stopping), instead of making a second one.
MARKER = "<!-- meeting-copilot task {task_key} -->"
# A draft left "creating" longer than this lost its request (the HTTP timeout is 15 s): it can
# be confirmed again, and the retry looks for the issue first.
STALE_CLAIM_S = 120
LOOKUP_PAGES = 5  # issues updated since the draft was made, 100 a page, newest first


def _find_by_marker(
    http: httpx.Client, base: str, repo: str, token: str, marker: str, since: str
) -> tuple[int, str] | None:
    """The issue of ``repo`` whose body holds ``marker``, among those updated since ``since``."""
    for page in range(1, LOOKUP_PAGES + 1):
        resp = http.get(
            f"{base}/repos/{repo}/issues",
            headers=_github_headers(token),
            params={
                "state": "all",
                "since": since,
                "sort": "created",
                "direction": "desc",
                "per_page": 100,
                "page": page,
            },
        )
        if resp.status_code != 200:
            raise GitHubIssueError(_github_error_detail(resp, token), status_code=502)
        items = resp.json()
        for item in items:
            if "pull_request" not in item and marker in (item.get("body") or ""):
                return int(item["number"]), str(item["html_url"])
        if len(items) < 100:
            return None
    return None


@contextmanager
def _client_ctx(client: httpx.Client | None) -> Iterator[httpx.Client]:
    if client is not None:
        yield client
    else:
        with httpx.Client(timeout=15.0) as owned:
            yield owned


def confirm_and_create(
    conn: sqlite3.Connection,
    issue_id: int,
    settings: Settings,
    *,
    confirm: bool,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Explicitly confirm and create a GitHub Issue with atomic claim and idempotency."""
    if confirm is not True:
        raise ValueError(
            "Explicit confirmation (confirm=True) is required to create a GitHub Issue."
        )

    with _issue_lock(issue_id):
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT *, (julianday('now') - julianday(updated_at)) * 86400 AS age_s"
                " FROM action_item_issues WHERE id = ?",
                (issue_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise NotFoundError(f"Issue draft #{issue_id} not found")
            if row["status"] == "created" and row["issue_number"] is not None:
                conn.rollback()
                return {"issue": _row_to_dict(row), "already_created": True}
            stale = row["status"] == "creating" and row["age_s"] > STALE_CLAIM_S
            # A failed or lost attempt may have made the issue all the same.
            look_first = row["status"] == "failed" or stale
            if row["status"] == "rolled_back" or (row["status"] == "creating" and not stale):
                conn.rollback()
                raise IssueConflictError(
                    f"Issue #{issue_id} cannot be created from status {row['status']!r}"
                )

            token = _token_value(settings)
            raw_repo = (str(row["repo"]) or settings.github_repo or "").strip()
            try:
                effective_repo = validate_repo(raw_repo)
            except ValueError as exc:
                conn.rollback()
                raise GitHubIssueError(str(exc), status_code=422) from None

            title = redact_secrets(str(row["title"])).strip()
            if not title:
                conn.rollback()
                raise ValueError("Issue title must not be empty.")
            title = _clip_title(title, MAX_ISSUE_TITLE_CHARS)
            body = redact_secrets(str(row["body"]))
            labels = parse_labels(json.loads(row["labels"]))

            cur = conn.execute(
                "UPDATE action_item_issues"
                " SET status = 'creating', repo = ?, error_message = NULL,"
                " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
                " WHERE id = ? AND status IN ('draft', 'failed', 'creating')",
                (effective_repo, issue_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                raise IssueConflictError(f"Issue #{issue_id} could not be claimed for creation")
            marker = MARKER.format(task_key=row["task_key"])
            since = str(row["created_at"])
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise

    base = settings.github_api_url.rstrip("/")
    try:
        with _client_ctx(client) as http:
            found = (
                _find_by_marker(http, base, effective_repo, token, marker, since)
                if look_first
                else None
            )
            if found is None:
                resp = http.post(
                    f"{base}/repos/{effective_repo}/issues",
                    headers=_github_headers(token),
                    json={"title": title, "body": f"{body.rstrip()}\n\n{marker}", "labels": labels},
                )
                if resp.status_code not in (200, 201):
                    raise GitHubIssueError(_github_error_detail(resp, token), status_code=502)
                payload = resp.json()
            else:
                log.info("Draft %d: found the issue an earlier attempt made", issue_id)
                payload = {"number": found[0], "html_url": found[1]}
        issue_number = payload.get("number")
        issue_url = payload.get("html_url")
        if not isinstance(issue_number, int) or isinstance(issue_number, bool):
            raise GitHubIssueError("GitHub API returned an invalid issue number.", status_code=502)
        if not isinstance(issue_url, str) or not HTTP_URL_RE.match(issue_url):
            raise GitHubIssueError(
                "GitHub API returned an invalid issue html_url.", status_code=502
            )
    except GitHubIssueError as exc:
        safe_msg = _sanitize_error(str(exc), token)
        with _issue_lock(issue_id), conn:
            conn.execute(
                "UPDATE action_item_issues"
                " SET status = 'failed', error_message = ?,"
                " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
                " WHERE id = ? AND status = 'creating'",
                (safe_msg, issue_id),
            )
        raise GitHubIssueError(safe_msg, status_code=exc.status_code) from None
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        safe_msg = _sanitize_error(f"GitHub issue creation failed: {exc}", token)
        with _issue_lock(issue_id), conn:
            conn.execute(
                "UPDATE action_item_issues"
                " SET status = 'failed', error_message = ?,"
                " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
                " WHERE id = ? AND status = 'creating'",
                (safe_msg, issue_id),
            )
        raise GitHubIssueError(safe_msg, status_code=502) from None

    with _issue_lock(issue_id), conn:
        conn.execute(
            "UPDATE action_item_issues"
            " SET status = 'created', issue_number = ?, issue_url = ?, error_message = NULL,"
            " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
            " WHERE id = ? AND status = 'creating'",
            (issue_number, issue_url, issue_id),
        )
    log.info("Created GitHub issue #%d in %s (draft %d)", issue_number, effective_repo, issue_id)
    return {"issue": get_issue(conn, issue_id), "already_created": False}


def rollback_issue(
    conn: sqlite3.Connection,
    issue_id: int,
    settings: Settings,
    *,
    confirm: bool,
    reason: str = "",
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Comment on and close a created GitHub Issue, updating SQLite only if both succeed."""
    if confirm is not True:
        raise ValueError(
            "Explicit confirmation (confirm=True) is required to roll back a GitHub Issue."
        )

    with _issue_lock(issue_id):
        row = conn.execute("SELECT * FROM action_item_issues WHERE id = ?", (issue_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"Issue draft #{issue_id} not found")
        if row["status"] == "rolled_back":
            return {"issue": _row_to_dict(row), "already_rolled_back": True}
        if row["status"] != "created" or row["issue_number"] is None:
            raise IssueConflictError(
                f"Issue #{issue_id} cannot be rolled back in status {row['status']!r}"
            )
        issue_number = int(row["issue_number"])
        token = _token_value(settings)
        raw_repo = (str(row["repo"]) or settings.github_repo or "").strip()
        try:
            effective_repo = validate_repo(raw_repo)
        except ValueError as exc:
            raise GitHubIssueError(str(exc), status_code=422) from None

    clean_reason = redact_secrets(reason.strip())
    comment_body = "Rolled back by Meeting Copilot." + (
        f"\n\nReason: {clean_reason}" if clean_reason else ""
    )
    base = settings.github_api_url.rstrip("/")
    headers = _github_headers(token)
    comment_url = f"{base}/repos/{effective_repo}/issues/{issue_number}/comments"
    issue_api_url = f"{base}/repos/{effective_repo}/issues/{issue_number}"

    try:
        with _client_ctx(client) as http:
            comment_resp = http.post(comment_url, headers=headers, json={"body": comment_body})
            if comment_resp.status_code not in (200, 201):
                raise GitHubIssueError(_github_error_detail(comment_resp, token), status_code=502)
            close_resp = http.patch(
                issue_api_url,
                headers=headers,
                json={"state": "closed", "state_reason": "not_planned"},
            )
            if close_resp.status_code not in (200, 201):
                raise GitHubIssueError(_github_error_detail(close_resp, token), status_code=502)
    except GitHubIssueError as exc:
        safe_msg = _sanitize_error(str(exc), token)
        with _issue_lock(issue_id), conn:
            conn.execute(
                "UPDATE action_item_issues"
                " SET error_message = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
                " WHERE id = ? AND status = 'created'",
                (safe_msg, issue_id),
            )
        raise GitHubIssueError(safe_msg, status_code=exc.status_code) from None
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        safe_msg = _sanitize_error(f"GitHub issue rollback failed: {exc}", token)
        with _issue_lock(issue_id), conn:
            conn.execute(
                "UPDATE action_item_issues"
                " SET error_message = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
                " WHERE id = ? AND status = 'created'",
                (safe_msg, issue_id),
            )
        raise GitHubIssueError(safe_msg, status_code=502) from None

    with _issue_lock(issue_id), conn:
        conn.execute(
            "UPDATE action_item_issues"
            " SET status = 'rolled_back', error_message = NULL,"
            " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
            " WHERE id = ? AND status = 'created'",
            (issue_id,),
        )
    log.info(
        "Rolled back GitHub issue #%d in %s (draft %d)", issue_number, effective_repo, issue_id
    )
    return {"issue": get_issue(conn, issue_id), "already_rolled_back": False}
