"""Black-box acceptance tests for R3: migration 0011, Glossary morphology, API/CLI/hot-reload."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from meeting_copilot import glossary as glossary_mod
from meeting_copilot.api import context, create_app
from meeting_copilot.audio import Channel
from meeting_copilot.capture.pipeline import LiveCapture
from meeting_copilot.capture.vad import WINDOW, EnergyVAD
from meeting_copilot.cli import main
from meeting_copilot.cli.common import load_glossary
from meeting_copilot.config import load_settings
from meeting_copilot.db import (
    _split_statements,
    available_migrations,
    connect,
    migrate,
    open_db,
    schema_version,
)
from meeting_copilot.glossary import Glossary, Term, upsert_term
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.live import LiveHub
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.stt.base import Segment, STTEngine

BASE = "http://127.0.0.1:8765"
WEB = {"X-MC-Client": "web"}
REPO_ROOT = Path(__file__).parents[1]


def _apply_up_to(conn: sqlite3.Connection, max_version: int) -> None:
    for version, _name, sql in available_migrations():
        if version > max_version:
            break
        with conn:
            for stmt in _split_statements(sql):
                conn.execute(stmt)
            conn.execute(f"PRAGMA user_version = {version}")


def test_migration_0011_from_v8_and_fresh_db(isolated_env: Path):
    # 1. Fresh DB
    fresh = open_db(":memory:")
    assert schema_version(fresh) >= 11
    tables = {r[0] for r in fresh.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"glossary_terms", "action_item_issues"} <= tables
    ff_cols = {r[1] for r in fresh.execute("PRAGMA table_info(folder_files)")}
    f_cols = {r[1] for r in fresh.execute("PRAGMA table_info(folders)")}
    assert "reason_codes" in ff_cols  # 0009
    assert "error_codes" in f_cols

    # 2. Upgrade from v8 with pre-existing data
    v8 = connect(isolated_env / "v8.sqlite3")
    _apply_up_to(v8, 8)
    assert schema_version(v8) == 8
    mid = v8.execute(
        "INSERT INTO meetings (title, source, started_at, stt_engine, language)"
        " VALUES ('M1', 'file', '2026-12-01T10:00:00Z', 'fake', 'ru')"
    ).lastrowid
    fid = v8.execute("INSERT INTO folders (path) VALUES ('/tmp/docs')").lastrowid
    v8.execute(
        "INSERT INTO folder_files (folder_id, rel_path, kind, size_bytes, mtime_ns, status, reason)"
        " VALUES (?, 'a.pdf', 'pdf', 10, 1, 'skipped', 'no text found')",
        (fid,),
    )
    v8.commit()

    assert migrate(v8) >= 11
    v8_tables = {r[0] for r in v8.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"glossary_terms", "action_item_issues"} <= v8_tables

    # action_item_issues accepts 'creating' and rejects unknown statuses
    v8.execute(
        "INSERT INTO action_item_issues"
        " (meeting_id, task_key, item_index, title, body, labels, repo, status)"
        " VALUES (?, 'k1', 0, 'T', 'B', '[]', 'o/r', 'creating')",
        (mid,),
    )
    with pytest.raises(sqlite3.IntegrityError):
        v8.execute(
            "INSERT INTO action_item_issues"
            " (meeting_id, task_key, item_index, title, body, labels, repo, status)"
            " VALUES (?, 'k2', 1, 'T', 'B', '[]', 'o/r', 'bogus')",
            (mid,),
        )
    v8.close()
    fresh.close()


def test_snowballstemmer_is_absent_from_glossary():
    glossary_src = (REPO_ROOT / "src" / "meeting_copilot" / "glossary.py").read_text("utf-8")
    assert "snowballstemmer" not in glossary_src
    assert "snowballstemmer" not in vars(glossary_mod)


@pytest.mark.parametrize(
    ("terms", "text", "expected"),
    [
        # Russian morphology safety for short (< 6 chars) terms: exact match only
        (
            [Term("Pod", ("под",))],
            "под столом, подумать, поддержка, подождать и просто под",
            "Pod столом, подумать, поддержка, подождать и просто Pod",
        ),
        (
            [Term("Helm", ("хелм",))],
            "поддержка хелм чарта, но не хелма и не захлебнуться",
            "поддержка Helm чарта, но не хелма и не захлебнуться",
        ),
        # Jira vs Russian word "жиру" and compound "суперджира"
        (
            [Term("Jira", ("джира", "джиру"))],
            "с жиру беситься, суперджира, завести тикет в джиру и джира",
            "с жиру беситься, суперджира, завести тикет в Jira и Jira",
        ),
        # Long (>= 6 chars) inflected variants get safe suffix matching
        (
            [Term("Kubernetes", ("кубернетис",))],
            "деплой в кубернетисе, поды кубернетиса, работа с кубернетисом",
            "деплой в Kubernetes, поды Kubernetes, работа с Kubernetes",
        ),
        # 7+-char vowel-ending variant strips final vowel before suffix matching
        (
            [Term("Prometheus", ("прометеус",)), Term("Grafana", ("графана",))],
            "метрики в графане и алерт из графанами",
            "метрики в Grafana и алерт из Grafana",
        ),
        # Exact-before-prefix precedence
        (
            [
                Term("Kubernetes", ("кубернетис",)),
                Term("K8s-Cluster", ("кубернетисом",)),
            ],
            "в кубернетиса но с кубернетисом",
            "в Kubernetes но с K8s-Cluster",
        ),
        # Single-pass non-re-replacement
        (
            [
                Term("Alpha Beta", ("альфа",)),
                Term("Gamma", ("Beta",)),
            ],
            "запускаем альфа",
            "запускаем Alpha Beta",
        ),
    ],
)
def test_glossary_golden_morphology_rules(terms: list[Term], text: str, expected: str):
    assert Glossary(terms).apply(text) == expected


def test_glossary_api_crud_preview_conflicts_and_demo_disablement(isolated_env: Path):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM())
    client = TestClient(app, base_url=BASE)

    assert client.get("/api/glossary").json()["terms"] == []

    # Empty canonical -> 422
    assert (
        client.post(
            "/api/glossary", headers=WEB, json={"canonical": "   ", "variants": []}
        ).status_code
        == 422
    )

    # Create
    r1 = client.post(
        "/api/glossary",
        headers=WEB,
        json={"canonical": "Kubernetes", "variants": ["кубернетис"]},
    )
    assert r1.status_code == 201
    term_id = r1.json()["term"]["id"]

    # Preview applies effective glossary
    prev = client.post("/api/glossary/preview", headers=WEB, json={"text": "деплоим в кубернетисе"})
    assert prev.status_code == 200 and prev.json()["output"] == "деплоим в Kubernetes"

    # Conflict: variant matches another term's canonical -> 409
    conflict = client.post(
        "/api/glossary",
        headers=WEB,
        json={"canonical": "Helm", "variants": ["kubernetes"]},
    )
    assert conflict.status_code == 409

    # Update
    upd = client.put(
        f"/api/glossary/{term_id}",
        headers=WEB,
        json={"canonical": "K8s", "variants": ["кубернетис", "кубер"]},
    )
    assert upd.status_code == 200 and upd.json()["term"]["canonical"] == "K8s"
    assert (
        client.post("/api/glossary/preview", headers=WEB, json={"text": "кубер"}).json()["output"]
        == "K8s"
    )

    # Delete + 404 on missing
    assert client.delete(f"/api/glossary/{term_id}", headers=WEB).status_code == 200
    assert client.delete(f"/api/glossary/{term_id}", headers=WEB).status_code == 404
    assert (
        client.put(
            f"/api/glossary/{term_id}",
            headers=WEB,
            json={"canonical": "X", "variants": []},
        ).status_code
        == 404
    )

    # Demo mode: /api/glossary routes return 404
    demo_settings = load_settings(
        mode="demo",
        demo_secret="s" * 32,
        data_dir=isolated_env / "demo_data",
        llm_provider="fake",
    )
    demo_client = TestClient(
        create_app(demo_settings, embedder=FakeEmbedder(), llm=FakeLLM()), base_url=BASE
    )
    assert demo_client.get("/api/glossary").status_code == 404
    assert (
        demo_client.post(
            "/api/glossary", headers=WEB, json={"canonical": "X", "variants": []}
        ).status_code
        == 404
    )


def test_glossary_cli_and_common_db_persistence(monkeypatch, isolated_env: Path, capsys):
    monkeypatch.setenv("MC_DATA_DIR", str(isolated_env / "data"))
    toml = isolated_env / "seed.toml"
    toml.write_text('[[term]]\ncanonical = "Redis"\nvariants = ["редис"]\n', encoding="utf-8")

    assert main(["glossary", "import-toml", str(toml)]) == 0
    assert main(["glossary", "add", "ClickHouse", "--variants", "кликхаус,клик"]) == 0
    assert main(["glossary", "list"]) == 0
    out = capsys.readouterr().out
    assert "Redis" in out and "ClickHouse" in out

    assert main(["glossary", "apply", "данные в кликхаусе и редис"]) == 0
    assert capsys.readouterr().out.strip() == "данные в ClickHouse и Redis"

    settings = load_settings(data_dir=isolated_env / "data")
    loaded = load_glossary(settings, None)
    assert loaded.apply("кликхаусе") == "ClickHouse"

    # Delete Redis (#1) and confirm DB persistence survives without re-seeding from TOML
    assert main(["glossary", "delete", "1"]) == 0
    assert load_glossary(settings, None).apply("редис") == "редис"

    # Demo mode refuses `mc glossary` with exit code 2
    monkeypatch.setenv("MC_MODE", "demo")
    monkeypatch.setenv("MC_DEMO_SECRET", "s" * 32)
    assert main(["glossary", "list"]) == 2


class _PhraseSTT(STTEngine):
    name = "phrase"
    supports_prompt = True

    def __init__(self, phrases: dict[float, str]) -> None:
        self.phrases = phrases

    def transcribe(self, samples, *, language, prompt=None, timestamps=True):
        level = round(float(np.max(np.abs(samples))), 2) if len(samples) else 0.0
        text = self.phrases.get(level, "")
        return [Segment(0.0, len(samples) / 16_000, text)] if text else []


def test_glossary_hot_reload_in_live_capture(isolated_env: Path, monkeypatch):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM())
    client = TestClient(app, base_url=BASE)
    ctx = app.state.ctx

    session = LiveHub().create("HotReload", "agent")
    stt = _PhraseSTT({0.3: "поднимаем кубернетис", 0.6: "поднимаем таргетинг"})
    capture = LiveCapture(
        session,
        stt,
        EnergyVAD(),
        channels=[Channel.ME],
        language="ru",
        glossary=ctx.glossary,
    )

    def send_phrase(level: float) -> None:
        silence = np.zeros(10 * WINDOW, dtype=np.float32)
        speech = np.full(30 * WINDOW, level, dtype=np.float32)
        tail = np.zeros(45 * WINDOW, dtype=np.float32)
        for chunk in (silence, speech, tail):
            capture.feed(Channel.ME, chunk)

    def wait_finals(count: int) -> None:
        deadline = time.monotonic() + 5.0
        while len(session.segments) < count:
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out waiting for {count} segments")
            time.sleep(0.01)

    try:
        # Before adding "кубернетис"
        send_phrase(0.3)
        wait_finals(1)
        assert session.segments[0].text == "поднимаем кубернетис"

        # Add a term via the API -> the next phrase sees it
        resp = client.post(
            "/api/glossary",
            headers=WEB,
            json={"canonical": "Kubernetes", "variants": ["кубернетис"]},
        )
        assert resp.status_code == 201

        send_phrase(0.3)
        wait_finals(2)
        assert session.segments[1].text == "поднимаем Kubernetes"

        # The command line is another process: the running server must see its edits too.
        monkeypatch.setenv("MC_DATA_DIR", str(settings.data_dir))
        assert main(["glossary", "add", "Targeting", "--variants", "таргетинг"]) == 0
        send_phrase(0.6)
        wait_finals(3)
        assert session.segments[2].text == "поднимаем Targeting"

        unchanged = ctx.glossary()
        assert ctx.glossary() is unchanged  # the matcher is built once per edit
        assert main(["glossary", "delete", "2"]) == 0
        assert ctx.glossary().apply("таргетинг") == "таргетинг"
    finally:
        capture.finish()


def test_a_call_keeps_its_glossary_when_the_database_cannot_be_read(isolated_env, monkeypatch):
    settings = load_settings(data_dir=isolated_env / "data")
    conn = open_db(settings.db_path)
    upsert_term(conn, "Kubernetes", ["кубернетис"])
    conn.close()
    cache = context.GlossaryCache(settings.db_path, None)
    before = cache.get()

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(context, "connect", locked)
    assert cache.get() is before
    with pytest.raises(sqlite3.OperationalError):  # nothing to fall back to
        context.GlossaryCache(settings.db_path, None).get()
