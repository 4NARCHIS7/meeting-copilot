"""Thin-proxy local read-only MCP server over stdio JSON-RPC 2.0.

When the local HTTP API server is reachable, tool calls proxy to it (avoiding a second
embedding model in memory). When the server is down or goes away mid-request (any
``httpx.TransportError``), queries fall back to read-only SQLite (``?mode=ro``,
``PRAGMA query_only = ON``) + FTS5.

Import isolation: this module MUST NOT import ``torch``, ``torchaudio``, ``gigaam``,
``onnxruntime``, ``tokenizers``, ``huggingface_hub``, ``fastapi``, ``uvicorn``,
``kb.search``, ``kb.store``, ``transcripts``, ``rag``, or ``numpy``.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

import httpx

from meeting_copilot import __version__
from meeting_copilot.agents.action_items import action_items_from_db, format_timestamp
from meeting_copilot.config import Mode, Settings
from meeting_copilot.kb.redact import redact_value
from meeting_copilot.kb.text import fts_query, stems

log = logging.getLogger("meeting_copilot.mcp")

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
CONNECT_TIMEOUT_S = 0.2
READ_TIMEOUT_S = 2.0
MAX_QUERY_CHARS = 1000

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CHANNEL_LABELS = {"me": "Я", "them": "Собеседник", "mixed": "Спикер"}

_READ_ONLY_ANNOTATIONS: dict[str, bool] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "meetings_list",
        "description": "List recorded meetings ordered from newest to oldest.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 20,
                    "description": "Maximum number of meetings to return (1-100).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Number of meetings to skip for pagination.",
                },
                "has_summary": {
                    "type": "boolean",
                    "description": "Filter by whether a meeting summary exists.",
                },
            },
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "meeting_get",
        "description": "Get details, summary, and transcript segments for a single meeting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "meeting_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Meeting ID to retrieve.",
                },
                "include_segments": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to include transcript segments.",
                },
                "max_segments": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000,
                    "default": 500,
                    "description": "Maximum number of segments to return (1-2000).",
                },
            },
            "required": ["meeting_id"],
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "meetings_search",
        "description": "Search across meeting transcripts using hybrid search (or FTS5 fallback).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_QUERY_CHARS,
                    "description": "Search query text.",
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                    "description": "Maximum number of matching chunks (1-20).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "kb_search",
        "description": (
            "Search the knowledge base across meetings and documents "
            "(hybrid search when server is running, FTS5 fallback otherwise)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_QUERY_CHARS,
                    "description": "Search query text.",
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                    "description": "Maximum number of matching chunks (1-20).",
                },
                "kind": {
                    "type": "string",
                    "enum": ["all", "meeting", "document"],
                    "default": "all",
                    "description": "Restrict search to meetings, documents, or all.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "action_items_list",
        "description": "List extracted meeting action items and their linked issue status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "meeting_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Filter action items by meeting ID.",
                },
                "status": {
                    "type": "string",
                    "description": (
                        "Filter by issue status: untracked, draft, creating, "
                        "created, rolled_back, or failed."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 50,
                    "description": "Maximum number of action items to return (1-200).",
                },
            },
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "live_context_get",
        "description": (
            "Get recent transcript segments, rolling summary, and context window "
            "from an active live meeting session (requires running local API server)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Live session ID; defaults to the active live session.",
                },
                "max_segments": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "default": 50,
                    "description": "Maximum number of recent segments to return (1-500).",
                },
            },
            "additionalProperties": False,
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
]

_TOOL_NAMES = frozenset(t["name"] for t in TOOL_DEFINITIONS)


class _ServerUnavailable(Exception):
    """Raised when the local API server is unreachable (ConnectError / TimeoutException)."""


class _ProxyHTTPError(Exception):
    """Raised when the local API server returned a non-2xx or invalid HTTP response."""

    def __init__(self, tool_result: dict[str, Any]) -> None:
        super().__init__("proxy HTTP error")
        self.tool_result = tool_result


class _ToolValidationError(ValueError):
    """Raised when tool arguments fail schema validation."""


def build_base_url(host: str, port: int) -> str:
    """Build an HTTP base URL, bracketing bare IPv6 hosts like ``::1``."""
    h = host.strip()
    formatted = f"[{h}]" if ":" in h and not h.startswith("[") else h
    return f"http://{formatted}:{port}"


@contextmanager
def _open_readonly(db_path: Path) -> Iterator[sqlite3.Connection]:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 1000")
        yield conn
    finally:
        conn.close()


def _tool_ok(payload: dict[str, Any]) -> dict[str, Any]:
    scrubbed = redact_value(payload)
    return {
        "content": [{"type": "text", "text": json.dumps(scrubbed, ensure_ascii=False)}],
        "isError": False,
    }


def _tool_error(
    message: str, *, status_code: int | None = None, detail: Any = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"error": message}
    if status_code is not None:
        payload["status_code"] = status_code
    if detail is not None:
        payload["detail"] = detail
    scrubbed = redact_value(payload)
    return {
        "content": [{"type": "text", "text": json.dumps(scrubbed, ensure_ascii=False)}],
        "isError": True,
    }


def _jsonrpc_result(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _int_arg(args: dict[str, Any], name: str, *, default: int, min_val: int, max_val: int) -> int:
    val = args.get(name)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise _ToolValidationError(f"Parameter '{name}' must be an integer.")
    if val < min_val or val > max_val:
        raise _ToolValidationError(f"Parameter '{name}' must be between {min_val} and {max_val}.")
    return val


def _req_int_arg(args: dict[str, Any], name: str, *, min_val: int) -> int:
    if name not in args or args[name] is None:
        raise _ToolValidationError(f"Missing required parameter '{name}'.")
    val = args[name]
    if isinstance(val, bool) or not isinstance(val, int):
        raise _ToolValidationError(f"Parameter '{name}' must be an integer.")
    if val < min_val:
        raise _ToolValidationError(f"Parameter '{name}' must be >= {min_val}.")
    return val


def _opt_int_arg(args: dict[str, Any], name: str, *, min_val: int) -> int | None:
    val = args.get(name)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise _ToolValidationError(f"Parameter '{name}' must be an integer.")
    if val < min_val:
        raise _ToolValidationError(f"Parameter '{name}' must be >= {min_val}.")
    return val


def _bool_arg(args: dict[str, Any], name: str, *, default: bool) -> bool:
    val = args.get(name)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise _ToolValidationError(f"Parameter '{name}' must be a boolean.")
    return val


def _opt_bool_arg(args: dict[str, Any], name: str) -> bool | None:
    val = args.get(name)
    if val is None:
        return None
    if not isinstance(val, bool):
        raise _ToolValidationError(f"Parameter '{name}' must be a boolean.")
    return val


def _req_str_arg(args: dict[str, Any], name: str, *, min_len: int, max_len: int) -> str:
    val = args.get(name)
    if not isinstance(val, str):
        raise _ToolValidationError(f"Parameter '{name}' must be a string.")
    if len(val) < min_len or len(val) > max_len:
        raise _ToolValidationError(
            f"Parameter '{name}' length must be between {min_len} and {max_len}."
        )
    return val


def _opt_str_arg(args: dict[str, Any], name: str) -> str | None:
    val = args.get(name)
    if val is None:
        return None
    if not isinstance(val, str):
        raise _ToolValidationError(f"Parameter '{name}' must be a string.")
    return val


def _enum_arg(args: dict[str, Any], name: str, *, default: str, allowed: tuple[str, ...]) -> str:
    val = args.get(name)
    if val is None:
        return default
    if not isinstance(val, str) or val not in allowed:
        raise _ToolValidationError(f"Parameter '{name}' must be one of: {', '.join(allowed)}.")
    return val


def _format_citation(
    *,
    is_meeting: bool,
    source_title: str,
    source_date: str | None,
    t_start: float | None,
    t_end: float | None,
    page: int | None,
    section: str | None,
    document_kind: str | None,
) -> str:
    if is_meeting:
        date = f" ({source_date[:10]})" if source_date else ""
        span = ""
        if t_start is not None:
            span = f", {format_timestamp(float(t_start))}"
            if t_end is not None and float(t_end) > float(t_start):
                span += f"–{format_timestamp(float(t_end))}"
        return f"{source_title}{date}{span}"
    if page is not None:
        unit = "слайд" if document_kind == "pptx" else "стр."
        where = f"{source_title}, {unit} {page}"
        return f"{where} › {section}" if section else where
    if section:
        return f"{source_title} › {section}"
    return source_title


class MCPServer:
    """Stdio JSON-RPC 2.0 MCP server with HTTP proxy and read-only SQLite fallback."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        base_url: str | None = None,
        db_path: Path | None = None,
    ) -> None:
        self.settings = settings
        self.db_path = db_path if db_path is not None else settings.db_path
        self.base_url = (
            base_url
            if base_url is not None
            else build_base_url(settings.api_host, settings.api_port)
        )
        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            timeout = httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S, read=READ_TIMEOUT_S)
            client_kwargs: dict[str, Any] = {
                "base_url": self.base_url,
                "headers": {"X-MC-Client": "mcp"},
                "timeout": timeout,
            }
            if transport is not None:
                client_kwargs["transport"] = transport
            self._client = httpx.Client(**client_kwargs)
            self._owns_client = True

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> MCPServer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ stdio / JSON-RPC

    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        inp = sys.stdin if stdin is None else stdin
        out = sys.stdout if stdout is None else stdout
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            reply = self.handle_line(line)
            if reply is not None:
                out.write(reply + "\n")
                out.flush()

    def handle_line(self, line: str) -> str | None:
        try:
            msg = json.loads(line)
        except (json.JSONDecodeError, RecursionError):  # RecursionError: nested too deep
            return json.dumps(_jsonrpc_error(None, -32700, "Parse error"), ensure_ascii=False)
        if not isinstance(msg, dict):
            return json.dumps(_jsonrpc_error(None, -32600, "Invalid Request"), ensure_ascii=False)
        try:
            resp = self.handle_message(msg)
        except Exception:  # one bad request must not end the session for the client
            log.exception("MCP request failed")
            if "id" not in msg:
                return None
            resp = _jsonrpc_error(msg["id"], -32603, "Internal error")
        if resp is None:
            return None
        return json.dumps(resp, ensure_ascii=False)

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        has_id = "id" in msg
        msg_id = msg.get("id")
        method = msg.get("method")
        if msg.get("jsonrpc") != "2.0" or not isinstance(method, str):
            if not has_id:
                return None
            return _jsonrpc_error(msg_id, -32600, "Invalid Request")

        if method.startswith("notifications/"):
            return None if not has_id else _jsonrpc_result(msg_id, {})

        params = msg.get("params")
        if params is not None and not isinstance(params, dict):
            if not has_id:
                return None
            return _jsonrpc_error(msg_id, -32602, "Invalid params")
        params_dict: dict[str, Any] = params or {}

        if method == "initialize":
            requested = params_dict.get("protocolVersion")
            version = (
                requested
                if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            result = {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "meeting-copilot", "version": __version__},
            }
            return None if not has_id else _jsonrpc_result(msg_id, result)

        if method == "ping":
            return None if not has_id else _jsonrpc_result(msg_id, {})

        if method == "tools/list":
            return None if not has_id else _jsonrpc_result(msg_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            name = params_dict.get("name")
            if not isinstance(name, str) or name not in _TOOL_NAMES:
                if not has_id:
                    return None
                return _jsonrpc_error(msg_id, -32602, f"Unknown tool: {name!r}")
            raw_args = params_dict.get("arguments")
            if raw_args is None:
                args: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                if not has_id:
                    return None
                return _jsonrpc_error(msg_id, -32602, "Tool arguments must be an object")
            tool_res = self.call_tool(name, args)
            return None if not has_id else _jsonrpc_result(msg_id, tool_res)

        if not has_id:
            return None
        return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")

    # ------------------------------------------------------------------ tool dispatch

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "meetings_list":
                return self._meetings_list(arguments)
            if name == "meeting_get":
                return self._meeting_get(arguments)
            if name == "meetings_search":
                return self._meetings_search(arguments)
            if name == "kb_search":
                return self._kb_search(arguments)
            if name == "action_items_list":
                return self._action_items_list(arguments)
            if name == "live_context_get":
                return self._live_context_get(arguments)
        except _ToolValidationError as exc:
            return _tool_error(str(exc), status_code=422)
        return _tool_error(f"Unknown tool: {name}")

    # ------------------------------------------------------------------ HTTP proxy helper

    def _proxy_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute an HTTP request against the local API server.

        Raises ``_ServerUnavailable`` when no whole answer came (every call here only reads,
        so SQLite can answer instead), and ``_ProxyHTTPError`` on non-2xx or invalid responses.
        """
        try:
            resp = self._client.request(
                method,
                path,
                params=params,
                json=json_body,
                headers={"X-MC-Client": "mcp"},
            )
        except httpx.TransportError as exc:
            log.debug("Local API unavailable (%s %s): %s", method, path, exc)
            raise _ServerUnavailable from exc

        if resp.status_code >= 400:
            detail: Any = None
            try:
                body = resp.json()
                detail = body.get("detail", body) if isinstance(body, dict) else body
            except ValueError:
                detail = resp.text[:500] if resp.text else resp.reason_phrase
            raise _ProxyHTTPError(
                _tool_error(
                    f"HTTP {resp.status_code}: {detail}",
                    status_code=resp.status_code,
                    detail=detail,
                )
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise _ProxyHTTPError(
                _tool_error(f"Invalid JSON from local server: {exc}", status_code=502)
            ) from exc
        if not isinstance(payload, dict):
            raise _ProxyHTTPError(
                _tool_error("Unexpected response payload from local server", status_code=502)
            )
        return payload

    # ------------------------------------------------------------------ tools

    def _meetings_list(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = _int_arg(args, "limit", default=20, min_val=1, max_val=100)
        offset = _int_arg(args, "offset", default=0, min_val=0, max_val=1_000_000)
        has_summary = _opt_bool_arg(args, "has_summary")

        try:
            data = self._proxy_request("GET", "/api/meetings")
            meetings = list(data.get("meetings", []))
            if has_summary is not None:
                meetings = [m for m in meetings if bool(m.get("has_summary")) is has_summary]
            total = len(meetings)
            return _tool_ok(
                {
                    "meetings": meetings[offset : offset + limit],
                    "total": total,
                    "limit": limit,
                    "offset": offset,
                    "mode": "proxy",
                }
            )
        except _ProxyHTTPError as exc:
            return exc.tool_result
        except _ServerUnavailable:
            return self._meetings_list_sqlite(limit=limit, offset=offset, has_summary=has_summary)

    def _meetings_list_sqlite(
        self, *, limit: int, offset: int, has_summary: bool | None
    ) -> dict[str, Any]:
        if not self.db_path.exists():
            return _tool_ok(
                {
                    "meetings": [],
                    "total": 0,
                    "limit": limit,
                    "offset": offset,
                    "mode": "sqlite_fallback",
                }
            )
        where = ""
        if has_summary is True:
            where = " WHERE EXISTS (SELECT 1 FROM meeting_summaries x WHERE x.meeting_id = m.id)"
        elif has_summary is False:
            where = (
                " WHERE NOT EXISTS (SELECT 1 FROM meeting_summaries x WHERE x.meeting_id = m.id)"
            )
        try:
            with _open_readonly(self.db_path) as conn:
                total = int(
                    conn.execute(f"SELECT COUNT(*) FROM meetings m{where}").fetchone()[0]  # noqa: S608
                )
                rows = conn.execute(
                    "SELECT m.id, m.workspace, m.title, m.started_at, m.duration_s,"  # noqa: S608
                    " m.source_name, m.stt_engine, m.language,"
                    " (SELECT COUNT(*) FROM segments s WHERE s.meeting_id = m.id) AS segments,"
                    " EXISTS (SELECT 1 FROM meeting_summaries x"
                    f" WHERE x.meeting_id = m.id) AS has_summary FROM meetings m{where}"
                    " ORDER BY m.started_at DESC, m.id DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        except sqlite3.Error as exc:
            return _tool_error(f"Database error: {exc}")

        meetings = [
            {
                "id": int(r["id"]),
                "title": r["title"],
                "started_at": r["started_at"],
                "duration_s": r["duration_s"],
                "source_name": r["source_name"],
                "stt_engine": r["stt_engine"],
                "language": r["language"],
                "shared": r["workspace"] == "shared",
                "editable": True,
                "segments": int(r["segments"]),
                "has_summary": bool(r["has_summary"]),
            }
            for r in rows
        ]
        return _tool_ok(
            {
                "meetings": meetings,
                "total": total,
                "limit": limit,
                "offset": offset,
                "mode": "sqlite_fallback",
            }
        )

    def _meeting_get(self, args: dict[str, Any]) -> dict[str, Any]:
        meeting_id = _req_int_arg(args, "meeting_id", min_val=1)
        include_segments = _bool_arg(args, "include_segments", default=True)
        max_segments = _int_arg(args, "max_segments", default=500, min_val=1, max_val=2000)

        try:
            data = self._proxy_request("GET", f"/api/meetings/{meeting_id}")
            if not include_segments:
                data["segments"] = []
            else:
                segs = list(data.get("segments", []))
                if len(segs) > max_segments:
                    data["segments"] = segs[:max_segments]
                    data["segments_truncated"] = True
            return _tool_ok(data)
        except _ProxyHTTPError as exc:
            return exc.tool_result
        except _ServerUnavailable:
            return self._meeting_get_sqlite(
                meeting_id=meeting_id,
                include_segments=include_segments,
                max_segments=max_segments,
            )

    def _meeting_get_sqlite(
        self, *, meeting_id: int, include_segments: bool, max_segments: int
    ) -> dict[str, Any]:
        if not self.db_path.exists():
            return _tool_error(f"Meeting {meeting_id} not found.", status_code=404)
        try:
            with _open_readonly(self.db_path) as conn:
                conn.execute("BEGIN DEFERRED")
                try:
                    row = conn.execute(
                        "SELECT id, workspace, title, started_at, duration_s,"
                        " source_name, stt_engine, language"
                        " FROM meetings WHERE id = ?",
                        (meeting_id,),
                    ).fetchone()
                    if row is None:
                        return _tool_error(f"Meeting {meeting_id} not found.", status_code=404)

                    seg_rows: list[sqlite3.Row] = []
                    truncated = False
                    if include_segments:
                        seg_rows = conn.execute(
                            "SELECT channel, speaker, t_start, t_end, text"
                            " FROM segments WHERE meeting_id = ?"
                            " ORDER BY t_start, channel, id LIMIT ?",
                            (meeting_id, max_segments + 1),
                        ).fetchall()
                        if len(seg_rows) > max_segments:
                            seg_rows = seg_rows[:max_segments]
                            truncated = True

                    summary_row = conn.execute(
                        "SELECT content FROM meeting_summaries WHERE meeting_id = ?",
                        (meeting_id,),
                    ).fetchone()
                finally:
                    conn.rollback()
        except sqlite3.Error as exc:
            return _tool_error(f"Database error: {exc}")

        meeting = {
            "id": int(row["id"]),
            "title": row["title"],
            "started_at": row["started_at"],
            "duration_s": row["duration_s"],
            "source_name": row["source_name"],
            "stt_engine": row["stt_engine"],
            "language": row["language"],
            "shared": row["workspace"] == "shared",
            "editable": True,
        }
        segments = [
            {
                "id": idx,
                "channel": r["channel"],
                "label": _CHANNEL_LABELS.get(r["channel"], r["channel"]),
                "speaker": r["speaker"],
                "t_start": float(r["t_start"]),
                "t_end": float(r["t_end"]),
                "timestamp": format_timestamp(float(r["t_start"])),
                "text": r["text"],
            }
            for idx, r in enumerate(seg_rows, start=1)
        ]
        summary: dict[str, Any] | None = None
        if summary_row is not None:
            summary = json.loads(summary_row["content"])
            if isinstance(summary, dict):
                for key in ("decisions", "action_items"):
                    items = summary.get(key)
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict) and "timestamp" not in item:
                                item["timestamp"] = format_timestamp(
                                    float(item.get("t_start") or 0.0)
                                )
        payload: dict[str, Any] = {
            "meeting": meeting,
            "segments": segments,
            "summary": summary,
            "mode": "sqlite_fallback",
        }
        if truncated:
            payload["segments_truncated"] = True
        return _tool_ok(payload)

    def _meetings_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _req_str_arg(args, "query", min_len=1, max_len=MAX_QUERY_CHARS)
        k = _int_arg(args, "k", default=5, min_val=1, max_val=20)
        return self._search_impl(query=query, k=k, kind="meeting")

    def _kb_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _req_str_arg(args, "query", min_len=1, max_len=MAX_QUERY_CHARS)
        k = _int_arg(args, "k", default=5, min_val=1, max_val=20)
        kind = _enum_arg(args, "kind", default="all", allowed=("all", "meeting", "document"))
        return self._search_impl(query=query, k=k, kind=kind)

    def _search_impl(self, *, query: str, k: int, kind: str) -> dict[str, Any]:
        try:
            data = self._proxy_request(
                "POST",
                "/api/search",
                json_body={"query": query, "k": k, "mode": "hybrid", "kind": kind},
            )
            return _tool_ok(data)
        except _ProxyHTTPError as exc:
            return exc.tool_result
        except _ServerUnavailable:
            return self._search_sqlite(query=query, k=k, kind=kind)

    def _search_sqlite(self, *, query: str, k: int, kind: str) -> dict[str, Any]:
        trimmed = query.strip()[:MAX_QUERY_CHARS]
        empty_payload: dict[str, Any] = {
            "query": trimmed,
            "mode": "fts_fallback",
            "kind": kind,
            "best_vector_score": None,
            "lexical_coverage": 0.0,
            "identifier_match": False,
            "hits": [],
        }
        if not trimmed or not self.db_path.exists():
            return _tool_ok(empty_payload)
        match = fts_query(trimmed)
        if match is None:
            return _tool_ok(empty_payload)

        clauses = ["chunks_fts MATCH ?"]
        if kind == "meeting":
            clauses.append("c.meeting_id IS NOT NULL")
        elif kind == "document":
            clauses.append("c.document_id IS NOT NULL")

        sql = (
            "SELECT f.rowid AS chunk_id, -bm25(chunks_fts) AS score, f.stems AS chunk_stems,"  # noqa: S608
            " c.text, c.meeting_id, c.document_id, c.t_start, c.t_end, c.page, c.section,"
            " m.title AS meeting_title, m.started_at AS meeting_date,"
            " d.name AS document_name, d.kind AS document_kind"
            " FROM chunks_fts f"
            " JOIN chunks c ON c.id = f.rowid"
            " LEFT JOIN meetings m ON m.id = c.meeting_id"
            " LEFT JOIN documents d ON d.id = c.document_id"
            f" WHERE {' AND '.join(clauses)}"
            " ORDER BY bm25(chunks_fts) LIMIT ?"
        )
        try:
            with _open_readonly(self.db_path) as conn:
                rows = conn.execute(sql, (match, k)).fetchall()
        except sqlite3.Error as exc:
            return _tool_error(f"Database error: {exc}")

        wanted = set(stems(trimmed))
        identifiers = {s for s in wanted if any(ch.isdigit() for ch in s) and len(s) >= 3}
        row_stems_list = [set(str(r["chunk_stems"] or "").split()) for r in rows]
        coverage = (
            max((len(wanted & rs) / len(wanted) for rs in row_stems_list[:3]), default=0.0)
            if wanted
            else 0.0
        )

        hits: list[dict[str, Any]] = []
        any_id_match = False
        for rank, (r, row_stems) in enumerate(zip(rows, row_stems_list, strict=True), start=1):
            is_meeting = r["meeting_id"] is not None
            source_title = str(r["meeting_title"] if is_meeting else r["document_name"])
            source_date = r["meeting_date"] if is_meeting else None
            doc_kind = None if is_meeting else r["document_kind"]
            id_match = bool(identifiers and identifiers <= row_stems)
            if id_match:
                any_id_match = True
            hits.append(
                {
                    "chunk_id": int(r["chunk_id"]),
                    "score": float(r["score"]),
                    "fts_rank": rank,
                    "vector_rank": None,
                    "vector_score": None,
                    "identifier_match": id_match,
                    "kind": "meeting" if is_meeting else "document",
                    "source_id": int(r["meeting_id"] if is_meeting else r["document_id"]),
                    "source_title": source_title,
                    "source_date": source_date,
                    "citation": _format_citation(
                        is_meeting=is_meeting,
                        source_title=source_title,
                        source_date=source_date,
                        t_start=r["t_start"],
                        t_end=r["t_end"],
                        page=r["page"],
                        section=r["section"],
                        document_kind=doc_kind,
                    ),
                    "t_start": r["t_start"],
                    "t_end": r["t_end"],
                    "page": r["page"],
                    "section": r["section"],
                    "document_kind": doc_kind,
                    "text": r["text"],
                }
            )
        return _tool_ok(
            {
                "query": trimmed,
                "mode": "fts_fallback",
                "kind": kind,
                "best_vector_score": None,
                "lexical_coverage": coverage,
                "identifier_match": any_id_match,
                "hits": hits,
            }
        )

    def _action_items_list(self, args: dict[str, Any]) -> dict[str, Any]:
        meeting_id = _opt_int_arg(args, "meeting_id", min_val=1)
        status = _opt_str_arg(args, "status")
        limit = _int_arg(args, "limit", default=50, min_val=1, max_val=200)

        params: dict[str, Any] = {"limit": limit}
        if meeting_id is not None:
            params["meeting_id"] = meeting_id
        if status is not None:
            params["status"] = status

        try:
            data = self._proxy_request("GET", "/api/action-items", params=params)
            return _tool_ok(data)
        except _ProxyHTTPError as exc:
            return exc.tool_result
        except _ServerUnavailable:
            return self._action_items_list_sqlite(meeting_id=meeting_id, status=status, limit=limit)

    def _action_items_list_sqlite(
        self, *, meeting_id: int | None, status: str | None, limit: int
    ) -> dict[str, Any]:
        if not self.db_path.exists():
            return _tool_ok({"items": []})
        try:
            with _open_readonly(self.db_path) as conn:
                payload = action_items_from_db(
                    conn, meeting_id=meeting_id, status=status, limit=limit
                )
        except sqlite3.Error as exc:
            return _tool_error(f"Database error: {exc}")
        return _tool_ok(payload)

    def _live_context_get(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = _opt_str_arg(args, "session_id")
        max_segments = _int_arg(args, "max_segments", default=50, min_val=1, max_val=500)

        if session_id is not None and not _SESSION_ID_RE.fullmatch(session_id):
            return _tool_error("Invalid session_id format.", status_code=422)

        try:
            target_id = session_id
            if target_id is None:
                listed = self._proxy_request("GET", "/api/live")
                sessions = listed.get("sessions", [])
                live_sessions = [
                    s for s in sessions if isinstance(s, dict) and s.get("state") == "live"
                ]
                if not live_sessions:
                    return _tool_ok(
                        {
                            "active": False,
                            "mode": "proxy",
                            "session": None,
                            "segments": [],
                            "summary": None,
                        }
                    )
                target_id = str(live_sessions[0]["id"])

            data = self._proxy_request(
                "GET",
                f"/api/live/{target_id}/context",
                params={"max_segments": max_segments},
            )
            return _tool_ok(data)
        except _ProxyHTTPError as exc:
            return exc.tool_result
        except _ServerUnavailable:
            return _tool_ok(
                {
                    "active": False,
                    "mode": "sqlite_fallback",
                    "session": None,
                    "segments": [],
                    "summary": None,
                    "message": "Local server is not running; live context is unavailable.",
                }
            )


def serve_stdio(settings: Settings) -> int:
    """Run the stdio MCP server until EOF (refusing demo mode)."""
    if settings.mode is Mode.DEMO:
        print("MCP server is disabled in demo mode (MC_MODE=demo).", file=sys.stderr)
        return 2
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        # A lone surrogate comes out as \udXXX, which is how JSON writes it anyway.
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        with MCPServer(settings) as server:
            server.serve()
    except (KeyboardInterrupt, BrokenPipeError):
        return 0
    return 0
