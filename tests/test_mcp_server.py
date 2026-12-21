"""Black-box acceptance tests for R1: thin-proxy local read-only MCP server (`mc mcp`)."""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from meeting_copilot import __version__
from meeting_copilot.api import create_app
from meeting_copilot.audio import Channel
from meeting_copilot.cli import main
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.store import ingest_document, reindex_meeting
from meeting_copilot.mcp.server import MCPServer, _open_readonly, build_base_url
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import summarize_meeting
from meeting_copilot.transcripts import StoredSegment, save_meeting

BASE = "http://127.0.0.1:8765"
SUMMARY_SCRIPT = (
    "САММАРИ:\n- Согласовали перенос релиза.\n"
    "РЕШЕНИЯ:\n- [00:10] Перенос релиза | «переносим релиз на пятницу»\n"
    "ЗАДАЧИ:\n- [00:25] Олег — подготовить чеклист; срок: завтра | «подготовлю чеклист»\n"
)


class _RecordedASGIBridge(httpx.BaseTransport):
    """Forwards sync httpx requests to a FastAPI TestClient while recording headers and URLs."""

    def __init__(self, test_client: TestClient) -> None:
        self._tc = test_client
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        resp = self._tc.request(
            request.method,
            str(request.url),
            headers=request.headers,
            content=request.content,
        )
        return httpx.Response(resp.status_code, headers=resp.headers, content=resp.content)


def _rpc(msg_id: int | str | None, method: str, params: dict | None = None) -> dict:
    msg: dict = {"jsonrpc": "2.0", "method": method}
    if msg_id is not None:
        msg["id"] = msg_id
    if params is not None:
        msg["params"] = params
    return msg


def _call_tool(server: MCPServer, name: str, arguments: dict | None = None) -> tuple[dict, bool]:
    resp = server.handle_message(
        _rpc(1, "tools/call", {"name": name, "arguments": arguments or {}})
    )
    assert resp is not None and "result" in resp
    res = resp["result"]
    payload = json.loads(res["content"][0]["text"])
    return payload, bool(res["isError"])


@pytest.fixture
def seeded_env(isolated_env: Path):
    settings = load_settings(
        data_dir=isolated_env / "data",
        llm_provider="fake",
        rag_min_cosine=0.0,
        github_repo="acme/copilot",
    )
    conn = open_db(settings.db_path)
    embedder = FakeEmbedder()
    mid = save_meeting(
        conn,
        title="Планёрка платформы",
        source_name="call.wav",
        duration_s=120.0,
        stt_engine="fake",
        language="ru",
        started_at="2026-12-01T10:00:00Z",
        segments=[
            StoredSegment(
                Channel.THEM,
                10.0,
                18.0,
                "переносим релиз на пятницу",
                "переносим релиз на пятницу",
                "Иван",
            ),
            StoredSegment(
                Channel.ME,
                25.0,
                35.0,
                "подготовлю чеклист и токен ghp_1234567890abcdef1234567890",
                "подготовлю чеклист и токен ghp_1234567890abcdef1234567890",
                None,
            ),
        ],
    )
    reindex_meeting(conn, embedder, mid)
    summarize_meeting(conn, FakeLLM(script=[SUMMARY_SCRIPT]), mid, settings)

    doc = isolated_env / "runbook.md"
    doc.write_text("# Runbook\n\nСервис ISSUE-404 отвечает на порту 8765.\n", encoding="utf-8")
    ingest_document(conn, embedder, doc, max_bytes=2**20)
    conn.close()
    return settings, mid


def test_jsonrpc_handshake_and_readonly_tool_annotations(seeded_env):
    settings, _ = seeded_env
    unreachable = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("off")))
    with MCPServer(settings, transport=unreachable) as server:
        init_resp = server.handle_message(
            _rpc(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}})
        )
        assert init_resp == {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "meeting-copilot", "version": __version__},
            },
        }
        assert server.handle_message(_rpc(None, "notifications/initialized")) is None
        assert server.handle_message(_rpc(2, "ping")) == {"jsonrpc": "2.0", "id": 2, "result": {}}

        tools_resp = server.handle_message(_rpc(3, "tools/list"))
        assert tools_resp is not None
        tools = tools_resp["result"]["tools"]
        names = [t["name"] for t in tools]
        assert names == [
            "meetings_list",
            "meeting_get",
            "meetings_search",
            "kb_search",
            "action_items_list",
            "live_context_get",
        ]
        for tool in tools:
            assert tool["annotations"] == {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            }


def test_proxy_mode_all_six_tools_and_guard_enforcement(seeded_env):
    settings, mid = seeded_env
    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM(script=[SUMMARY_SCRIPT]))
    tc = TestClient(app, base_url=BASE)
    bridge = _RecordedASGIBridge(tc)

    # X-MC-Client: mcp is allowed ONLY on GET/HEAD/OPTIONS and POST /api/search.
    assert (
        tc.post("/api/ask", headers={"X-MC-Client": "mcp"}, json={"question": "q"}).status_code
        == 403
    )
    assert (
        tc.post(f"/api/meetings/{mid}/summary", headers={"X-MC-Client": "mcp"}).status_code == 403
    )
    assert tc.delete(f"/api/meetings/{mid}", headers={"X-MC-Client": "mcp"}).status_code == 403

    with MCPServer(settings, transport=bridge, base_url=BASE) as server:
        listed, err = _call_tool(server, "meetings_list", {"has_summary": True})
        assert not err and listed["mode"] == "proxy" and listed["total"] == 1
        assert listed["meetings"][0]["id"] == mid

        got, err = _call_tool(server, "meeting_get", {"meeting_id": mid})
        assert not err and got["meeting"]["id"] == mid
        assert len(got["segments"]) == 2
        assert "[REDACTED]" in got["segments"][1]["text"]
        assert "ghp_" not in json.dumps(got)

        m_search, err = _call_tool(server, "meetings_search", {"query": "пятницу", "k": 5})
        assert not err and m_search["kind"] == "meeting"
        assert m_search["hits"] and all(h["kind"] == "meeting" for h in m_search["hits"])

        kb_res, err = _call_tool(
            server, "kb_search", {"query": "ISSUE-404", "k": 5, "kind": "document"}
        )
        assert not err and kb_res["kind"] == "document"
        assert kb_res["hits"] and kb_res["hits"][0]["kind"] == "document"

        actions, err = _call_tool(server, "action_items_list", {"meeting_id": mid})
        assert not err and len(actions["items"]) == 1
        assert actions["items"][0]["owner"] == "Олег"
        assert actions["items"][0]["status"] == "untracked"

        # live_context_get when idle -> active=false, mode=proxy (no SQLite fallback)
        idle, err = _call_tool(server, "live_context_get")
        assert not err
        assert idle == {
            "active": False,
            "mode": "proxy",
            "session": None,
            "segments": [],
            "summary": None,
        }

        # live_context_get with missing session_id -> 404 structured error without fallback
        missing, err = _call_tool(server, "live_context_get", {"session_id": "missing_session"})
        assert err and missing["status_code"] == 404

        # live_context_get with active session -> returns segments & scrubbed context window
        session = app.state.hub.create("Живой созвон", "agent")
        session.add_segment(
            StoredSegment(
                Channel.ME,
                1.0,
                4.0,
                "ключ sk-proj-abcdef1234567890abcdef в созвоне",
                "ключ sk-proj-abcdef1234567890abcdef в созвоне",
            )
        )
        active, err = _call_tool(server, "live_context_get")
        assert not err and active["active"] is True and active["mode"] == "proxy"
        assert active["session"]["id"] == session.id
        assert "[REDACTED]" in active["context_window_text"]
        assert "sk-proj-" not in json.dumps(active)

    assert bridge.requests
    assert all(r.headers.get("x-mc-client") == "mcp" for r in bridge.requests)
    assert all("origin" not in r.headers for r in bridge.requests)


def test_ipv6_base_url_bracketing(seeded_env):
    settings, _ = seeded_env
    assert build_base_url("::1", 8765) == "http://[::1]:8765"
    assert build_base_url("[::1]", 8765) == "http://[::1]:8765"

    ipv6_settings = settings.model_copy(update={"api_host": "::1", "api_port": 8765})
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"meetings": []})

    with MCPServer(ipv6_settings, transport=httpx.MockTransport(handler)) as server:
        payload, err = _call_tool(server, "meetings_list")
        assert not err and payload["mode"] == "proxy"
    assert seen_urls == ["http://[::1]:8765/api/meetings"]


def test_sqlite_fallback_mode_all_tools_and_path_with_hash(seeded_env, isolated_env):
    settings, mid = seeded_env
    # Copy seeded DB into a path containing `#` to exercise `.as_uri() + "?mode=ro"`.
    hash_dir = isolated_env / "folder#1"
    hash_dir.mkdir()
    hash_db = hash_dir / "copy#db.sqlite3"
    hash_db.write_bytes(settings.db_path.read_bytes())

    unreachable = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("down")))
    with MCPServer(settings, transport=unreachable, db_path=hash_db) as server:
        listed, err = _call_tool(server, "meetings_list")
        assert not err and listed["mode"] == "sqlite_fallback" and listed["total"] == 1

        got, err = _call_tool(server, "meeting_get", {"meeting_id": mid})
        assert not err and got["mode"] == "sqlite_fallback"
        assert "ghp_" not in json.dumps(got)

        m_search, err = _call_tool(server, "meetings_search", {"query": "пятницу"})
        assert not err and m_search["mode"] == "fts_fallback" and m_search["hits"]

        kb_res, err = _call_tool(server, "kb_search", {"query": "ISSUE-404", "kind": "document"})
        assert not err and kb_res["mode"] == "fts_fallback" and kb_res["hits"]
        assert kb_res["hits"][0]["identifier_match"] is True

        actions, err = _call_tool(server, "action_items_list")
        assert not err and len(actions["items"]) == 1

        live_res, err = _call_tool(server, "live_context_get")
        assert not err and live_res["active"] is False and live_res["mode"] == "sqlite_fallback"

    # Read-only SQLite connection must refuse any writes.
    with _open_readonly(hash_db) as ro_conn, pytest.raises(sqlite3.OperationalError):
        ro_conn.execute("CREATE TABLE should_fail (x INT)")


@pytest.mark.parametrize("error", [httpx.ReadError, httpx.RemoteProtocolError])
def test_a_server_that_goes_away_mid_request_is_read_from_sqlite(seeded_env, error):
    def lost(request: httpx.Request) -> httpx.Response:
        raise error("the connection broke off", request=request)

    settings, _ = seeded_env
    with MCPServer(settings, transport=httpx.MockTransport(lost)) as server:
        listed, err = _call_tool(server, "meetings_list")
        assert not err and listed["mode"] == "sqlite_fallback" and listed["total"] == 1
        found, err = _call_tool(server, "meetings_search", {"query": "пятницу"})
        assert not err and found["mode"] == "fts_fallback" and found["hits"]


def test_a_bad_request_gets_an_error_and_the_next_one_an_answer(seeded_env):
    settings, _ = seeded_env
    unreachable = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("down")))
    lone_surrogate = _rpc(7, "tools/call", {"name": "kb_search", "arguments": {"query": "\ud800"}})
    lines = [
        "[" * 100_000,  # nested too deep for the parser
        json.dumps(lone_surrogate),  # cannot be encoded, neither for HTTP nor for SQLite
        json.dumps(_rpc(8, "ping")),
    ]
    out = io.StringIO()
    with MCPServer(settings, transport=unreachable) as server:
        server.serve(stdin=io.StringIO("\n".join(lines) + "\n"), stdout=out)
    parse_error, internal, pong = (json.loads(line) for line in out.getvalue().splitlines())
    assert parse_error["error"]["code"] == -32700
    assert (internal["id"], internal["error"]["code"]) == (7, -32603)
    assert pong == {"jsonrpc": "2.0", "id": 8, "result": {}}


def test_sqlite_fallback_missing_and_unmigrated_db(isolated_env: Path):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    unreachable = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("down")))
    missing_db = isolated_env / "does_not_exist.sqlite3"

    with MCPServer(settings, transport=unreachable, db_path=missing_db) as server:
        listed, err = _call_tool(server, "meetings_list")
        assert not err and listed["meetings"] == [] and not missing_db.exists()
        searched, err = _call_tool(server, "kb_search", {"query": "релиз"})
        assert not err and searched["hits"] == [] and not missing_db.exists()
        got, err = _call_tool(server, "meeting_get", {"meeting_id": 1})
        assert err and got["status_code"] == 404 and not missing_db.exists()

    unmigrated_db = isolated_env / "empty.sqlite3"
    sqlite3.connect(unmigrated_db).close()
    with MCPServer(settings, transport=unreachable, db_path=unmigrated_db) as server:
        listed, err = _call_tool(server, "meetings_list")
        assert err and "Database error" in listed["error"]


def test_demo_mode_refuses_mc_mcp(monkeypatch, isolated_env: Path, capsys):
    monkeypatch.setenv("MC_MODE", "demo")
    monkeypatch.setenv("MC_DEMO_SECRET", "s" * 32)
    monkeypatch.setenv("MC_DATA_DIR", str(isolated_env / "data"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert main(["mcp"]) == 2
    assert "demo mode" in capsys.readouterr().err


def test_subprocess_mc_mcp_footprint_latency_and_import_isolation(seeded_env):
    settings, _ = seeded_env
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("MC_")}
    env["MC_DATA_DIR"] = str(settings.data_dir)
    env["MC_API_PORT"] = "59999"  # unreachable port -> instant ConnectError -> SQLite fallback

    # 1. Spawn real `mc mcp` CLI subprocess: check handshake, tools, RSS < 60 MB, latency < 100 ms.
    proc = subprocess.Popen(
        [sys.executable, "-m", "meeting_copilot.cli", "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None

        def send_recv(payload: dict) -> tuple[dict, float]:
            t0 = time.perf_counter()
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert line, f"EOF from mc mcp; stderr={proc.stderr.read() if proc.stderr else ''}"
            return json.loads(line), dt_ms

        init_resp, _ = send_recv(_rpc(1, "initialize", {"protocolVersion": "2025-03-26"}))
        assert init_resp["result"]["serverInfo"]["name"] == "meeting-copilot"
        proc.stdin.write(json.dumps(_rpc(None, "notifications/initialized")) + "\n")
        proc.stdin.flush()

        tools_resp, tools_ms = send_recv(_rpc(2, "tools/list"))
        assert len(tools_resp["result"]["tools"]) == 6
        assert tools_ms < 100.0

        list_resp, list_ms = send_recv(_rpc(3, "tools/call", {"name": "meetings_list"}))
        assert json.loads(list_resp["result"]["content"][0]["text"])["total"] == 1
        assert list_ms < 100.0

        search_resp, search_ms = send_recv(
            _rpc(4, "tools/call", {"name": "kb_search", "arguments": {"query": "ISSUE-404"}})
        )
        assert len(json.loads(search_resp["result"]["content"][0]["text"])["hits"]) == 1
        assert search_ms < 100.0

        ps_bin = shutil.which("ps") or "/bin/ps"
        rss_out = subprocess.check_output([ps_bin, "-o", "rss=", "-p", str(proc.pid)], text=True)  # noqa: S603
        rss_mb = int(rss_out.strip()) / 1024.0
        assert rss_mb < 60.0, f"mc mcp RSS too high: {rss_mb:.1f} MB"
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        proc.wait(timeout=5)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
    assert proc.returncode == 0

    # 2. Verify zero forbidden heavy modules are imported during `mc mcp` startup & execution.
    probe = (
        "import io, json, sys; "
        "sys.stdin = io.StringIO(json.dumps({'jsonrpc':'2.0','id':1,'method':'ping'}) + '\\n'); "
        "from meeting_copilot.cli import main; "
        "rc = main(['mcp']); "
        "forbidden = ['torch','torchaudio','gigaam','onnxruntime','tokenizers',"
        "'huggingface_hub','numpy','av','fastapi','uvicorn',"
        "'meeting_copilot.kb.search','meeting_copilot.kb.store',"
        "'meeting_copilot.rag','meeting_copilot.transcripts']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert rc == 0 and not loaded, f'rc={rc} loaded={loaded}'"
    )
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
