"""Black-box acceptance tests for R2: `POST /api/search` and deterministic secret redaction."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from folder_kit import FakeOcrExtractor

from meeting_copilot.api import create_app
from meeting_copilot.audio import Channel
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.demo.sandbox import COOKIE
from meeting_copilot.extract import Extracted, Part
from meeting_copilot.kb.chunking import Chunk
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.reader import OcrCache, read_file
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.kb.search import Mode, search
from meeting_copilot.kb.store import (
    PreparedDocument,
    import_transcript,
    ingest_document,
    reindex_all,
    reindex_meeting,
    save_folder_document,
    store_document,
)
from meeting_copilot.kb.text import fts_document
from meeting_copilot.mcp.server import MCPServer
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import transcript_text
from meeting_copilot.transcripts import StoredSegment, load_segments, save_meeting

BASE = "http://127.0.0.1:8765"
WEB = {"X-MC-Client": "web"}

SECRET_OPENAI = "sk-proj-secretOpenAIKey1234567890abcd"  # noqa: S105
SECRET_ANTHROPIC = "sk-ant-api03-secretAnthropic1234567890"  # noqa: S105
SECRET_GITHUB = "ghp_1234567890abcdef1234567890abcdef"  # noqa: S105
SECRET_AWS = "AKIAIOSFODNN7EXAMPLE"  # noqa: S105
SECRET_BEARER = "Bearer eyJhbGciOiJIUzI1NiJ9.payloadvalue"  # noqa: S105
SECRET_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    + "\n".join(f"line{i:03d} MIIEowIBAAKCAQEAw1234567890abcdef" for i in range(130))
    + "\n-----END RSA PRIVATE KEY-----"
)
ALL_SECRETS = (
    SECRET_OPENAI,
    SECRET_ANTHROPIC,
    SECRET_GITHUB,
    SECRET_AWS,
    SECRET_BEARER,
    "-----BEGIN RSA PRIVATE KEY-----",
    "-----END RSA PRIVATE KEY-----",
)


def _assert_no_secrets(text: str) -> None:
    assert "[REDACTED]" in text
    for needle in ("sk-proj-", "sk-ant-", "ghp_1234", "AKIAIOSFODNN7EXAMPLE", "eyJhbGciOi"):
        assert needle not in text
    assert "BEGIN RSA PRIVATE KEY" not in text
    assert "END RSA PRIVATE KEY" not in text


def test_post_api_search_metrics_and_kind_filtering_with_many_docs(isolated_env: Path):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    conn = open_db(settings.db_path)
    embedder = FakeEmbedder()

    # Ingest >30 high-scoring docs matching "AUTH-991" so unfiltered top-k would bury meetings.
    for i in range(35):
        doc = isolated_env / f"doc_{i:02d}.md"
        doc.write_text(
            f"# Документ {i}\n\nРегламент AUTH-991 для сервиса биллинга #{i}.\n",
            encoding="utf-8",
        )
        ingest_document(conn, embedder, doc, max_bytes=2**20)

    mid = save_meeting(
        conn,
        title="Ревью AUTH-991",
        source_name="review.wav",
        duration_s=60.0,
        stt_engine="fake",
        language="ru",
        started_at="2026-12-05T11:00:00Z",
        segments=[
            StoredSegment(
                Channel.ME,
                5.0,
                12.0,
                "Обсудили токен AUTH-991 и интеграцию.",
                "Обсудили токен AUTH-991 и интеграцию.",
            )
        ],
    )
    reindex_meeting(conn, embedder, mid)
    conn.close()

    client = TestClient(create_app(settings, embedder=embedder, llm=FakeLLM()), base_url=BASE)

    all_res = client.post(
        "/api/search",
        headers=WEB,
        json={"query": "AUTH-991 биллинга", "k": 5, "mode": "hybrid", "kind": "all"},
    )
    assert all_res.status_code == 200
    body = all_res.json()
    assert body["mode"] == "hybrid" and body["kind"] == "all"
    assert isinstance(body["best_vector_score"], float)
    assert 0.0 < body["lexical_coverage"] <= 1.0
    assert body["identifier_match"] is True
    assert len(body["hits"]) == 5
    first = body["hits"][0]
    assert "fts_rank" in first and "vector_score" in first and "identifier_match" in first
    assert first["identifier_match"] is True

    # Exact kind="meeting" must still find the meeting despite 35 matching documents.
    meeting_res = client.post(
        "/api/search",
        headers=WEB,
        json={"query": "AUTH-991", "k": 5, "mode": "hybrid", "kind": "meeting"},
    ).json()
    assert meeting_res["kind"] == "meeting"
    assert len(meeting_res["hits"]) == 1
    assert meeting_res["hits"][0]["kind"] == "meeting"
    assert meeting_res["hits"][0]["source_id"] == mid

    doc_res = client.post(
        "/api/search",
        headers=WEB,
        json={"query": "AUTH-991", "k": 4, "mode": "vector", "kind": "document"},
    ).json()
    assert doc_res["kind"] == "document" and len(doc_res["hits"]) == 4
    assert all(h["kind"] == "document" for h in doc_res["hits"])


def test_post_api_search_demo_workspace_isolation(isolated_env: Path):
    settings = load_settings(
        mode="demo",
        demo_secret="demo-secret-" + "y" * 32,
        data_dir=isolated_env / "data",
        llm_provider="fake",
        demo_requests_per_minute=1000,
    )
    conn = open_db(settings.db_path)
    embedder = FakeEmbedder()
    shared_doc = isolated_env / "shared.md"
    shared_doc.write_text("# Shared\n\nОбщий справочник DEPLOY-100.\n", encoding="utf-8")
    ingest_document(conn, embedder, shared_doc, max_bytes=2**20)
    conn.close()

    app = create_app(settings, embedder=embedder, llm=FakeLLM())
    visitor_a = TestClient(app, base_url=BASE)
    visitor_b = TestClient(app, base_url=BASE)

    up = visitor_a.post(
        "/api/documents",
        headers=WEB,
        files={
            "file": ("secret_a.txt", b"Private marker SECRET-A777 for visitor A.", "text/plain")
        },
    )
    assert up.status_code == 200
    assert COOKIE in visitor_a.cookies

    res_a = visitor_a.post("/api/search", headers=WEB, json={"query": "SECRET-A777", "k": 5}).json()
    assert any("SECRET-A777" in h["text"] for h in res_a["hits"])

    res_b = visitor_b.post("/api/search", headers=WEB, json={"query": "SECRET-A777", "k": 5}).json()
    assert all("SECRET-A777" not in h["text"] for h in res_b["hits"])

    shared_b = visitor_b.post(
        "/api/search", headers=WEB, json={"query": "DEPLOY-100", "k": 5}
    ).json()
    assert any("DEPLOY-100" in h["text"] for h in shared_b["hits"])


def test_secret_redaction_across_all_ingest_store_and_reindex_paths(isolated_env: Path):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    conn = open_db(settings.db_path)
    embedder = FakeEmbedder()

    # 1. ingest_document with multiline >220-word PEM spanning chunk boundaries + all secret kinds
    secret_doc = isolated_env / "creds.md"
    secret_doc.write_text(
        "# Credentials\n\n"
        f"OpenAI: {SECRET_OPENAI}\n"
        f"Anthropic: {SECRET_ANTHROPIC}\n"
        f"GitHub: {SECRET_GITHUB}\n"
        f"AWS: {SECRET_AWS}\n"
        f"Auth: {SECRET_BEARER}\n\n"
        f"{SECRET_PEM}\n",
        encoding="utf-8",
    )
    ingest_document(conn, embedder, secret_doc, max_bytes=2**20)

    # 2. store_document directly with unredacted PreparedDocument
    prep = PreparedDocument(
        name="direct.txt",
        kind="txt",
        sha256="a" * 64,
        size=100,
        pages=None,
        chunks=[
            Chunk(
                ordinal=0,
                text=f"Direct {SECRET_OPENAI}",
                search_text=f"direct.txt: Direct {SECRET_OPENAI}",
            )
        ],
    )
    store_document(conn, embedder, prep)

    # 3. save_folder_document directly with unredacted chunks
    save_folder_document(
        conn,
        embedder,
        name="folder/cfg.txt",
        kind="txt",
        sha256="b" * 64,
        size=64,
        pages=None,
        chunks=[
            Chunk(
                ordinal=0,
                text=f"Folder {SECRET_GITHUB}",
                search_text=f"folder/cfg.txt: Folder {SECRET_GITHUB}",
            )
        ],
    )

    # 4. import_transcript + reindex_meeting
    tr = isolated_env / "call.md"
    tr.write_text(
        f"# Call\n\n[00:05] Я: вот ключ {SECRET_AWS} и {SECRET_BEARER}\n",
        encoding="utf-8",
    )
    mid, _ = import_transcript(conn, embedder, tr, max_bytes=2**20)

    # Force a pre-existing unredacted segment + document chunk + FTS row, then reindex.
    conn.execute(
        "UPDATE segments SET text = ?, text_raw = ? WHERE meeting_id = ?",
        (SECRET_GITHUB, SECRET_GITHUB, mid),
    )
    conn.commit()
    reindex_meeting(conn, embedder, mid)

    legacy_doc_id = conn.execute(
        "INSERT INTO documents (workspace, name, kind, sha256, size_bytes)"
        " VALUES ('shared', 'legacy.txt', 'txt', ?, 10)",
        ("c" * 64,),
    ).lastrowid
    legacy_cid = conn.execute(
        "INSERT INTO chunks (document_id, workspace, ordinal, text, search_text)"
        " VALUES (?, 'shared', 0, ?, ?)",
        (legacy_doc_id, f"Legacy {SECRET_OPENAI}", f"legacy.txt: Legacy {SECRET_OPENAI}"),
    ).lastrowid
    conn.execute(
        "INSERT INTO chunks_fts (rowid, stems) VALUES (?, ?)",
        (legacy_cid, fts_document(f"legacy.txt: Legacy {SECRET_OPENAI}")),
    )
    conn.execute(
        "INSERT INTO chunk_vectors (chunk_id, vector) VALUES (?, ?)",
        (legacy_cid, b"\x00" * (embedder.dim * 4)),
    )
    conn.commit()
    reindex_all(conn, embedder)

    # Verify DB chunks, segments, and chunks_fts contain zero raw secrets.
    all_chunk_text = "\n".join(
        f"{r['text']}\n{r['search_text']}"
        for r in conn.execute("SELECT text, search_text FROM chunks").fetchall()
    )
    _assert_no_secrets(all_chunk_text)
    fts_rows = conn.execute("SELECT stems FROM chunks_fts").fetchall()
    fts_joined = "\n".join(str(r[0]) for r in fts_rows)
    assert "akiaiosfodnn7example" not in fts_joined
    assert "secretOpenAIKey" not in fts_joined.lower() or "secretopenaikey" not in fts_joined
    conn.close()

    # Verify POST /api/search and MCP tools never return scrubbed secrets.
    client = TestClient(create_app(settings, embedder=embedder, llm=FakeLLM()), base_url=BASE)
    search_resp = client.post(
        "/api/search", headers=WEB, json={"query": "Credentials", "k": 10}
    ).json()
    _assert_no_secrets(json.dumps(search_resp))

    unreachable = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("down")))
    with MCPServer(settings, transport=unreachable) as server:
        mcp_hit = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "kb_search", "arguments": {"query": "Credentials", "k": 10}},
            }
        )
        assert mcp_hit is not None
        mcp_text = mcp_hit["result"]["content"][0]["text"]
        _assert_no_secrets(mcp_text)


def test_secret_redaction_in_kb_reader_and_ocr_cache(isolated_env: Path):
    conn = open_db(isolated_env / "reader.sqlite3")
    cache = OcrCache(conn, "vision")
    cache.put("sha1", 1, f"Scanned secret {SECRET_GITHUB}")
    assert cache.get("sha1", 1) == "Scanned secret [REDACTED]"

    # Text file read_file path
    txt_file = isolated_env / "note.txt"
    txt_file.write_text(f"Note {SECRET_OPENAI} and {SECRET_PEM}", encoding="utf-8")
    fd = os.open(txt_file, os.O_RDONLY)
    try:
        res = read_file(
            fd,
            "txt",
            "note.txt",
            hashlib.sha256(txt_file.read_bytes()).hexdigest(),
            extractor=FakeOcrExtractor(),
            recognize=False,
        )
    finally:
        os.close(fd)
    joined = "\n".join(c.text for c in res.chunks)
    _assert_no_secrets(joined)

    # Extracted parts path (e.g. docx/pptx)
    class _PartExtractor(FakeOcrExtractor):
        def extract(self, fd: int, kind: str) -> Extracted:
            return Extracted(
                kind=kind,
                pages=1,
                parts=[Part(text=f"Slide {SECRET_AWS} {SECRET_BEARER}", page=1, section="Intro")],
                ocr_pages=[],
            )

    dummy = isolated_env / "dummy.docx"
    dummy.write_bytes(b"PK\x03\x04")
    fd2 = os.open(dummy, os.O_RDONLY)
    try:
        res2 = read_file(
            fd2, "docx", "dummy.docx", "d" * 64, extractor=_PartExtractor(), recognize=False
        )
    finally:
        os.close(fd2)
    _assert_no_secrets("\n".join(c.text for c in res2.chunks))
    conn.close()


def test_secret_redaction_in_live_context_and_ask_stream(isolated_env: Path):
    settings = load_settings(
        data_dir=isolated_env / "data", llm_provider="fake", rag_min_cosine=0.0
    )
    llm = FakeLLM()
    app = create_app(settings, embedder=FakeEmbedder(), llm=llm)
    client = TestClient(app, base_url=BASE)

    session = app.state.hub.create("Секретный звонок", "agent")
    session.add_segment(
        StoredSegment(
            Channel.ME,
            0.0,
            5.0,
            f"Используем ключ {SECRET_OPENAI} и {SECRET_GITHUB} на проде.",
            f"Используем ключ {SECRET_OPENAI} и {SECRET_GITHUB} на проде.",
        )
    )

    ctx_resp = client.get(f"/api/live/{session.id}/context")
    assert ctx_resp.status_code == 200
    ctx_json = ctx_resp.json()
    _assert_no_secrets(ctx_json["context_window_text"])
    _assert_no_secrets(json.dumps(ctx_json["segments"]))

    with client.stream(
        "POST",
        "/api/ask",
        headers=WEB,
        json={"question": "Какой ключ на проде?", "live_session_id": session.id},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        _ = stream_resp.read().decode("utf-8")

    assert llm.requests
    sent_sources = "\n".join(s.text for s in llm.requests[-1].sources)
    _assert_no_secrets(sent_sources)


def test_bearer_needs_a_token_so_ordinary_words_survive():
    for text in (
        "Используем Bearer authentication",
        "Bearer tokenization",
        "bearer tokenization scheme",
        "Bearer v2",
    ):
        assert redact_secrets(text) == text
    assert redact_secrets("Authorization: bearer 9f8e7d6c5b4a39281706f5e4") == (
        "Authorization: [REDACTED]"
    )
    assert redact_secrets("Bearer " + "x" * 40) == "[REDACTED]"
    assert redact_secrets(f"Auth: {SECRET_BEARER}") == "Auth: [REDACTED]"


def test_a_transcript_keeps_what_was_said_and_only_what_leaves_is_scrubbed(isolated_env: Path):
    conn = open_db(isolated_env / "data" / "db.sqlite3")
    embedder = FakeEmbedder()
    said = f"ключ {SECRET_AWS}, схема Bearer authentication"
    tr = isolated_env / "call.md"
    tr.write_text(f"# Call\n\n[00:05] Я: {said}\n", encoding="utf-8")
    mid, _ = import_transcript(conn, embedder, tr, max_bytes=2**20)
    reindex_meeting(conn, embedder, mid)
    reindex_all(conn, embedder)

    segment = conn.execute(
        "SELECT text, text_raw FROM segments WHERE meeting_id = ?", (mid,)
    ).fetchone()
    assert segment["text_raw"] == said and segment["text"] == said  # nothing lost
    chunks = "\n".join(r[0] for r in conn.execute("SELECT text FROM chunks"))
    assert SECRET_AWS not in chunks and "[REDACTED]" in chunks
    assert "Bearer authentication" in chunks
    prompt, _ = transcript_text(load_segments(conn, mid))  # what a summary sends to the model
    assert SECRET_AWS not in prompt and "Bearer authentication" in prompt

    # A chunk written before 0.5.0 still holds a secret: search scrubs it on the way out.
    doc = conn.execute(
        "INSERT INTO documents (workspace, name, kind, sha256, size_bytes)"
        " VALUES ('shared', 'old.txt', 'txt', ?, 10)",
        ("d" * 64,),
    ).lastrowid
    cid = conn.execute(
        "INSERT INTO chunks (document_id, workspace, ordinal, text, search_text)"
        " VALUES (?, 'shared', 0, ?, ?)",
        (doc, f"Старый {SECRET_GITHUB}", f"old.txt: Старый {SECRET_GITHUB}"),
    ).lastrowid
    conn.execute(
        "INSERT INTO chunks_fts (rowid, stems) VALUES (?, ?)",
        (cid, fts_document(f"old.txt: Старый {SECRET_GITHUB}")),
    )
    conn.commit()
    (hit,) = search(conn, embedder, "Старый", mode=Mode.FTS, kinds=["document"])
    assert hit.text == "Старый [REDACTED]"
    conn.close()
