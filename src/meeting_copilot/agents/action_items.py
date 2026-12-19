"""Shared pure-stdlib action-item contracts for API, HITL agent, and MCP fallback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from typing import Any

from meeting_copilot.kb.redact import redact_secrets

_FOLD = str.maketrans(
    {
        "ё": "е",
        "‹": "<",
        "›": ">",
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
        "„": '"',
        "–": "-",
        "—": "-",
        "\xa0": " ",
    }
)


def normalize_text(text: str) -> str:
    """Normalize text for stable task-key hashing (case, ё/е, quotes, dashes, whitespace)."""
    return " ".join(text.lower().translate(_FOLD).split())


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``MM:SS`` or ``H:MM:SS`` without importing heavy audio modules."""
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def compute_task_key(
    meeting_id: int,
    t_start: float,
    quote: str,
    text: str,
    occurrence: int = 0,
) -> str:
    """Deterministic 32-char hex task key for a meeting action item."""
    payload = json.dumps(
        [
            meeting_id,
            round(float(t_start), 3),
            normalize_text(quote),
            normalize_text(text),
            occurrence,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def action_items_from_db(
    conn: sqlite3.Connection,
    *,
    meeting_id: int | None = None,
    status: str | None = None,
    limit: int = 50,
    workspaces: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return action items from stored meeting summaries joined with ``action_item_issues``."""
    capped = max(1, min(int(limit), 200))

    clauses: list[str] = []
    params: list[Any] = []
    if meeting_id is not None:
        clauses.append("m.id = ?")
        params.append(int(meeting_id))
    if workspaces is not None:
        if not workspaces:
            return {"items": []}
        placeholders = ",".join("?" * len(workspaces))  # only "?" characters reach the SQL
        clauses.append(f"m.workspace IN ({placeholders})")
        params.extend(workspaces)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""

    rows = conn.execute(
        "SELECT m.id AS meeting_id, m.title AS meeting_title,"  # noqa: S608
        " m.started_at AS meeting_started_at, ms.content AS content"
        " FROM meeting_summaries ms"
        " JOIN meetings m ON m.id = ms.meeting_id"
        f"{where}"
        " ORDER BY m.started_at DESC, m.id DESC",
        params,
    ).fetchall()

    issues_by_key: dict[str, sqlite3.Row] = {}
    has_issues_table = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'action_item_issues'"
        ).fetchone()
        is not None
    )
    if has_issues_table:
        if meeting_id is not None:
            issue_rows = conn.execute(
                "SELECT id, task_key, status, issue_number, issue_url, repo"
                " FROM action_item_issues WHERE meeting_id = ?",
                (int(meeting_id),),
            ).fetchall()
        else:
            issue_rows = conn.execute(
                "SELECT id, task_key, status, issue_number, issue_url, repo FROM action_item_issues"
            ).fetchall()
        issues_by_key = {str(r["task_key"]): r for r in issue_rows}

    items: list[dict[str, Any]] = []
    for row in rows:
        mid = int(row["meeting_id"])
        data = json.loads(row["content"])
        raw_items = data.get("action_items") or []
        seen: dict[tuple[float, str, str], int] = {}
        for item_index, raw in enumerate(raw_items):
            t_start = float(raw.get("t_start") or 0.0)
            text = str(raw.get("text") or "")
            quote = str(raw.get("quote") or "")
            owner = raw.get("owner")
            due = raw.get("due")
            base = (round(t_start, 3), normalize_text(quote), normalize_text(text))
            occ = seen.get(base, 0)
            seen[base] = occ + 1
            task_key = compute_task_key(mid, t_start, quote, text, occ)
            issue = issues_by_key.get(task_key)
            item_status = str(issue["status"]) if issue is not None else "untracked"
            if status is not None and item_status != status:
                continue
            items.append(
                {
                    "task_key": task_key,
                    "meeting_id": mid,
                    "meeting_title": redact_secrets(str(row["meeting_title"])),
                    "meeting_started_at": str(row["meeting_started_at"]),
                    "item_index": item_index,
                    "t_start": t_start,
                    "timestamp": format_timestamp(t_start),
                    "owner": redact_secrets(str(owner)) if owner is not None else None,
                    "text": redact_secrets(text),
                    "due": redact_secrets(str(due)) if due is not None else None,
                    "quote": redact_secrets(quote),
                    "status": item_status,
                    "issue_id": int(issue["id"]) if issue is not None else None,
                    "issue_number": issue["issue_number"] if issue is not None else None,
                    "issue_url": issue["issue_url"] if issue is not None else None,
                    "repo": issue["repo"] if issue is not None else None,
                }
            )
            if len(items) >= capped:
                return {"items": items}
    return {"items": items}
