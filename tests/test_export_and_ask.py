"""Black-box acceptance tests for R4: Obsidian Markdown export & `CONTEXT_MAX_CHARS` invariant."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from meeting_copilot import live
from meeting_copilot.api import create_app
from meeting_copilot.audio import Channel
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import MeetingSummary, store_summary, summarize_meeting
from meeting_copilot.transcripts import StoredSegment, save_meeting

BASE = "http://127.0.0.1:8765"
WEB = {"X-MC-Client": "web"}
SUMMARY_TEXT = (
    "САММАРИ:\n- Согласовали перенос релиза.\n"
    "РЕШЕНИЯ:\n- [00:10] Перенос релиза | «переносим релиз на следующую неделю»\n"
    "ЗАДАЧИ:\n- [00:20] Анна — обновить ключи и конфиг; срок: пятница | «обновлю конфиг»\n"
)


def _split_frontmatter(md: str) -> tuple[dict, str]:
    assert md.startswith("---\n")
    _, fm_raw, body = md.split("---\n", 2)
    return yaml.safe_load(fm_raw), body


def test_context_max_chars_invariant():
    assert live.CONTEXT_MAX_CHARS == 1500


def test_meeting_markdown_export_structure_and_redaction(isolated_env: Path):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    conn = open_db(settings.db_path)
    mid = save_meeting(
        conn,
        title='Архитектура: "MVP" & релиз ghp_1234567890abcdef1234567890',
        source_name="call.wav",
        duration_s=125.0,
        stt_engine="fake",
        language="ru",
        started_at="2026-12-10T09:30:00Z",
        segments=[
            StoredSegment(
                Channel.THEM,
                10.0,
                15.0,
                "переносим релиз на следующую неделю",
                "переносим релиз на следующую неделю",
                "Борис",
            ),
            StoredSegment(
                Channel.ME,
                20.0,
                28.0,
                "обновлю конфиг, временный ключ sk-proj-secretOpenAIKey1234567890abcd",
                "обновлю конфиг, временный ключ sk-proj-secretOpenAIKey1234567890abcd",
                None,
            ),
        ],
    )
    summarize_meeting(conn, FakeLLM(script=[SUMMARY_TEXT]), mid, settings)

    # Second meeting without summary
    mid_plain = save_meeting(
        conn,
        title="Короткий синк",
        source_name="sync.wav",
        duration_s=30.0,
        stt_engine="fake",
        language="ru",
        started_at="2026-12-11T10:00:00Z",
        segments=[StoredSegment(Channel.ME, 0.0, 5.0, "привет", "привет")],
    )
    conn.close()

    client = TestClient(create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM()), base_url=BASE)

    resp = client.get(f"/api/meetings/{mid}/export?format=md")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "text/markdown; charset=utf-8"
    assert resp.headers["content-disposition"] == f'attachment; filename="meeting-{mid}.md"'

    md = resp.text
    fm, body = _split_frontmatter(md)
    assert fm["id"] == mid
    assert str(fm["date"]) == "2026-12-10"
    assert fm["started_at"] == "2026-12-10T09:30:00Z"
    assert fm["duration_s"] == 125.0
    assert fm["stt_engine"] == "fake"
    assert fm["language"] == "ru"
    assert fm["tags"] == ["meeting-copilot"]
    assert "[REDACTED]" in fm["title"] and "ghp_" not in fm["title"]

    assert "## Саммари" in body
    assert "## Решения" in body
    assert "## Задачи" in body
    assert "- [ ] [00:20] **Анна** — обновить ключи и конфиг (срок: пятница)" in body
    assert "## Транскрипт" in body
    assert "[00:10] **Собеседник (Борис)**: переносим релиз на следующую неделю" in body
    assert "[00:20] **Я**: обновлю конфиг, временный ключ [REDACTED]" in body
    assert "sk-proj-" not in md and "ghp_" not in md

    # Meeting without summary still exports valid frontmatter + transcript
    plain = client.get(f"/api/meetings/{mid_plain}/export?format=md")
    assert plain.status_code == 200
    assert "## Саммари" not in plain.text
    assert "## Транскрипт" in plain.text

    # Error cases
    assert client.get("/api/meetings/9999/export?format=md").status_code == 404
    assert client.get(f"/api/meetings/{mid}/export?format=pdf").status_code == 422


def test_an_incomplete_summary_says_so_in_the_markdown(isolated_env: Path):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    conn = open_db(settings.db_path)
    mid = save_meeting(
        conn,
        title="Планёрка",
        source_name=None,
        duration_s=20.0,
        stt_engine="fake",
        language="ru",
        segments=[StoredSegment(Channel.ME, 0.0, 5.0, "привет", "привет")],
    )
    cut = FakeLLM(script=["САММАРИ:\n- Поздоровались\nРЕШ"], stop_reasons=["max_tokens"])
    summarize_meeting(conn, cut, mid, settings)
    conn.close()
    client = TestClient(create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM()), base_url=BASE)
    text = client.get(f"/api/meetings/{mid}/export?format=md").text
    assert "- Поздоровались\n\n> Саммари неполное" in text
    assert "начало встречи" not in text

    late = MeetingSummary(points=["Конец"], read_from=3723.0)
    store_summary(open_db(settings.db_path), mid, late, workspace="shared")
    text = client.get(f"/api/meetings/{mid}/export?format=md").text
    assert "- Конец\n\n> Саммари составлено с [1:02:03]: начало встречи в него не вошло." in text


def test_meeting_markdown_export_demo_sandbox_isolation(isolated_env: Path):
    settings = load_settings(
        mode="demo",
        demo_secret="demo-secret-" + "z" * 32,
        data_dir=isolated_env / "data",
        llm_provider="fake",
        demo_requests_per_minute=1000,
    )
    conn = open_db(settings.db_path)
    shared_mid = save_meeting(
        conn,
        title="Публичная демо-встреча",
        source_name="demo.wav",
        duration_s=10.0,
        stt_engine="fake",
        language="ru",
        started_at="2026-12-01T10:00:00Z",
        segments=[StoredSegment(Channel.ME, 0.0, 5.0, "демо реплика", "демо реплика")],
        workspace="shared",
    )
    conn.close()

    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM())
    visitor_a = TestClient(app, base_url=BASE)
    visitor_b = TestClient(app, base_url=BASE)

    # Shared meeting is exportable by any visitor
    assert visitor_b.get(f"/api/meetings/{shared_mid}/export?format=md").status_code == 200

    # Create a private meeting owned by visitor A's sandbox workspace
    r_shared = visitor_a.get("/api/meetings")
    assert r_shared.status_code == 200
    from meeting_copilot.demo.sandbox import COOKIE, verify_visitor
    from meeting_copilot.workspace import sandbox_scope

    visitor_id = verify_visitor(settings.demo_secret.get_secret_value(), visitor_a.cookies[COOKIE])
    assert visitor_id is not None
    own_ws = sandbox_scope(visitor_id).own

    conn = open_db(settings.db_path)
    private_mid = save_meeting(
        conn,
        title="Приватная встреча A",
        source_name="priv.wav",
        duration_s=10.0,
        stt_engine="fake",
        language="ru",
        started_at="2026-12-02T10:00:00Z",
        segments=[StoredSegment(Channel.ME, 0.0, 5.0, "секрет A", "секрет A")],
        workspace=own_ws,
    )
    conn.close()

    assert visitor_a.get(f"/api/meetings/{private_mid}/export?format=md").status_code == 200
    assert visitor_b.get(f"/api/meetings/{private_mid}/export?format=md").status_code == 404
