"""Connected folders over HTTP and from the command line: local mode only."""

from __future__ import annotations

import shutil
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from folder_kit import make_office_folder, settle

from meeting_copilot.api import create_app
from meeting_copilot.bench.office import docx_bytes
from meeting_copilot.cli import main
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.folders import add_folder
from meeting_copilot.kb.embeddings import FakeEmbedder

WEB = {"X-MC-Client": "web"}


@pytest.fixture
def local(isolated_env):
    settings = load_settings(data_dir=isolated_env / "data")
    root = make_office_folder(isolated_env / "Work")
    with closing(open_db(settings.db_path)) as conn:
        folder = add_folder(conn, root, data_dir=settings.data_dir)
    app = create_app(settings, embedder=FakeEmbedder())
    client = TestClient(app, base_url="http://127.0.0.1")
    yield client, folder, root, app
    app.state.folders.stop()


def wait_synced(client, folder_id, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        f = client.get(f"/api/folders/{folder_id}").json()
        if f["synced_at"] and not f["syncing"] and not f["queued"]:
            return f
        time.sleep(0.05)
    raise AssertionError("the pass did not finish")


def test_folders_are_listed_synced_on_request_and_their_problems_shown(local):
    client, folder, _root, _ = local
    listed = client.get("/api/folders").json()
    assert [f["name"] for f in listed["folders"]] == ["Work"]
    assert listed["watching"] is False  # create_app alone does not watch; mc serve does
    assert client.post(f"/api/folders/{folder.id}/sync").status_code == 403  # no X-MC-Client
    assert client.post(f"/api/folders/{folder.id}/sync", headers=WEB).status_code == 202
    synced = wait_synced(client, folder.id)
    assert synced["stats"]["indexed"] == 4 and synced["error"] is None
    problems = {p["rel_path"]: p["reason"] for p in synced["problems"]}
    assert problems["deck/roadmap.pptx"] == "скрытые слайды не прочитаны: 1"  # Russian, by code
    assert client.get("/api/folders/999").status_code == 404
    assert client.post("/api/folders/999/sync", headers=WEB).status_code == 404


def test_a_folder_document_is_marked_and_cannot_be_deleted_from_the_ui(local):
    client, folder, _root, _ = local
    client.post(f"/api/folders/{folder.id}/sync", headers=WEB)
    wait_synced(client, folder.id)
    docs = client.get("/api/documents").json()["documents"]
    deck = next(d for d in docs if d["name"] == "Work/deck/roadmap.pptx")
    assert deck["in_folder"] is True and deck["kind"] == "pptx"
    r = client.delete(f"/api/documents/{deck['id']}", headers=WEB)
    assert r.status_code == 409 and "mc folders remove" in r.json()["detail"]


def test_local_uploads_take_office_files(local):
    client, *_ = local
    data = docx_bytes([("h1", "Итоги"), ("p", "Релиз переносится на 14 декабря.")])
    r = client.post("/api/documents", headers=WEB, files={"file": ("итоги.docx", data)})
    assert r.status_code == 200, r.text
    doc_id = r.json()["document"]["document_id"]
    chunks = client.get(f"/api/documents/{doc_id}").json()["chunks"]
    assert chunks[0]["section"] == "Итоги" and "14 декабря" in chunks[0]["text"]


def test_the_demo_has_no_folder_routes_and_no_office_uploads(isolated_env):
    from test_demo_api import demo_settings, visitor

    app = create_app(demo_settings(isolated_env), embedder=FakeEmbedder())
    client = visitor(app)
    assert app.state.folders is None
    assert client.get("/api/folders").status_code == 404
    assert client.post("/api/folders/1/sync", headers=WEB).status_code == 404
    data = docx_bytes([("p", "x")])
    r = client.post("/api/documents", headers=WEB, files={"file": ("a.docx", data)})
    assert r.status_code == 415


def test_cli_folders_round_trip(isolated_env, capsys):
    root = make_office_folder(isolated_env / "Docs")
    assert main(["folders", "add", str(root), "--no-ocr"]) == 0
    out = capsys.readouterr().out
    assert "4 new" in out
    assert main(["folders", "list"]) == 0
    assert "Docs" in capsys.readouterr().out
    (root / "notes.md").unlink()
    (root / "new.md").write_text("# Новое\n\nСвежая заметка.\n")
    settle(root / "new.md")
    assert main(["folders", "sync"]) == 0
    out = capsys.readouterr().out
    assert "1 new" in out and "1 removed" in out
    assert main(["search", "Свежая заметка"]) == 0
    assert "Docs/new.md" in capsys.readouterr().out
    assert main(["folders", "show", "1"]) == 0
    assert "roadmap.pptx" in capsys.readouterr().out
    assert main(["folders", "remove", "1"]) == 0
    assert "the files are untouched" in capsys.readouterr().out
    assert main(["folders", "list"]) == 0
    assert "No connected folders" in capsys.readouterr().out


def test_cli_refuses_folders_in_the_demo(monkeypatch, isolated_env, capsys):
    from test_demo_api import SECRET

    monkeypatch.setenv("MC_MODE", "demo")
    monkeypatch.setenv("MC_DEMO_SECRET", SECRET)
    assert main(["folders", "add", str(isolated_env)]) != 0
    assert "local" in capsys.readouterr().err.lower()


def test_folder_benchmark_runs_offline(isolated_env, capsys):
    from meeting_copilot.bench.folders import run_folder_bench

    bench = run_folder_bench(FakeEmbedder(), sets=2, scans=0)
    first, unchanged, edited, renamed, deleted = bench.passes
    assert first.report["added"] == 10 and first.report["failed"] == 0
    assert unchanged.read == 0 and edited.report["updated"] == 1
    assert renamed.report["linked"] == 1 and deleted.report["removed"] == 1
    assert main(["bench-folders", "--sets", "1", "--scans", "0", "--embedding", "fake"]) == 0
    assert "Unchanged folder" in capsys.readouterr().out


def test_folder_problems_and_errors_reach_the_ui_in_russian(local, isolated_env):
    client, folder, root, _ = local
    (root / "broken.docx").write_bytes(b"PK\x03\x04 not really a zip")
    settle(root / "broken.docx")
    client.post(f"/api/folders/{folder.id}/sync", headers=WEB)
    problems = {p["rel_path"]: p for p in wait_synced(client, folder.id)["problems"]}
    assert problems["broken.docx"]["status"] == "failed"
    assert problems["broken.docx"]["reason"] == "файл повреждён, прочитать его не удалось"
    assert "notes" not in problems["broken.docx"]
    db_path = load_settings(data_dir=isolated_env / "data").db_path
    with closing(open_db(db_path)) as conn:  # a row from before the codes
        conn.execute("UPDATE folder_files SET reason_codes = NULL WHERE rel_path = 'broken.docx'")
        conn.commit()
    reasons = {
        p["rel_path"]: p["reason"]
        for p in client.get(f"/api/folders/{folder.id}").json()["problems"]
    }
    assert reasons["broken.docx"] == "не удалось прочитать"

    shutil.rmtree(root)
    client.post(f"/api/folders/{folder.id}/sync", headers=WEB)
    deadline = time.monotonic() + 30
    while (f := client.get(f"/api/folders/{folder.id}").json())["error"] is None:
        assert time.monotonic() < deadline, "the pass did not finish"
        time.sleep(0.05)
    assert f["error"].startswith("Папка недоступна (")  # the OS's own words in brackets
