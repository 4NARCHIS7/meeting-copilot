"""Stage 4 HTTP API: protection, meetings, documents, audio jobs, summaries, live sessions."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from meeting_copilot.api import create_app
from meeting_copilot.audio import Channel
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.store import import_transcript
from meeting_copilot.rag.prompt import LIVE_SOURCE_TITLE
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.stt.fake import FakeSTT
from meeting_copilot.transcripts import StoredSegment

CORPUS = Path(__file__).parents[1] / "bench" / "kb"
BASE = "http://127.0.0.1:8765"
WEB = {"X-MC-Client": "web"}
SUMMARY = (
    "САММАРИ:\n- Релиз перенесли на 14 декабря.\nРЕШЕНИЯ:\n"
    "- [01:10] Релиз 14 декабря | «релиз мобильного приложения переносим"
    " с первого декабря на 14 декабря»\n"
    "ЗАДАЧИ:\n- [02:16] Олег — регресс; срок: 8 декабря | «Регресс беру я»\n"
)


@pytest.fixture
def app_env(isolated_env):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake", rag_min_cosine=0)
    conn = open_db(settings.db_path)
    mid, _ = import_transcript(
        conn, FakeEmbedder(), CORPUS / "meetings" / "2026-11-10_mobile_planning.md", max_bytes=2**20
    )
    conn.close()
    llm = FakeLLM(script=[SUMMARY] * 20)
    app = create_app(
        settings,
        embedder=FakeEmbedder(),
        llm=llm,
        stt=FakeSTT(["тестовая реплика"]),
        replay_sleep=lambda s: None,
    )
    return TestClient(app, base_url=BASE), app, mid, llm


def sse_events(text: str) -> list[tuple[str | None, str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(
            line.split(": ", 1)
            for line in block.splitlines()
            if ": " in line and not line.startswith(":")
        )
        if "event" in fields:
            out.append((fields.get("id"), fields["event"], json.loads(fields["data"])))
    return out


# ------------------------------------------------------------------- protection


def test_writes_need_the_client_header(app_env):
    client, _, mid, _ = app_env
    assert client.post(f"/api/meetings/{mid}/summary").status_code == 403
    assert client.post(f"/api/meetings/{mid}/summary", headers=WEB).status_code == 200


def test_cross_origin_writes_are_refused(app_env):
    client, _, mid, _ = app_env
    evil = {**WEB, "Origin": "https://evil.example"}
    assert client.delete(f"/api/meetings/{mid}", headers=evil).status_code == 403
    same = {**WEB, "Origin": BASE}
    assert client.post(f"/api/meetings/{mid}/reindex", headers=same).status_code == 200


def test_foreign_host_is_refused_in_local_mode(app_env):
    _, app, _, _ = app_env
    rebinding = TestClient(app, base_url="http://evil.example:8765")
    assert rebinding.get("/api/meetings").status_code == 403
    assert TestClient(app, base_url="http://localhost:8765").get("/api/meetings").status_code == 200


def test_security_headers_and_static_ui(app_env):
    client, *_ = app_env
    page = client.get("/")
    assert page.status_code == 200 and '<div id="app">' in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["x-frame-options"] == "DENY"
    assert page.headers["x-content-type-options"] == "nosniff"
    module = client.get("/web/app.mjs")
    assert module.headers["content-type"].startswith("text/javascript")


def test_an_update_never_mixes_old_and_new_files_of_the_ui(app_env):
    """The browser asks about every file each time: the page, and all it loads."""
    client, *_ = app_env
    page = client.get("/")
    files = re.findall(r'(?:src|href)="([^"]+)"', page.text)
    assert files and page.headers["cache-control"] == "no-cache"
    for path in [*files, "/web/ui.mjs", "/web/vendor/onest-latin.woff2"]:
        first = client.get(path)
        assert first.status_code == 200 and first.headers["cache-control"] == "no-cache", path
        again = client.get(path, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304 and again.headers["cache-control"] == "no-cache", path


# --------------------------------------------------------------------- meetings


def test_meeting_list_view_and_delete(app_env):
    client, _, mid, _ = app_env
    listed = client.get("/api/meetings").json()["meetings"]
    assert listed[0]["title"] == "Планёрка мобильной команды" and listed[0]["segments"] == 13
    view = client.get(f"/api/meetings/{mid}").json()
    assert view["segments"][1]["label"] == "Собеседник" and view["segments"][1]["speaker"] == "Олег"
    assert view["segments"][1]["timestamp"] == "00:12" and view["summary"] is None
    assert client.delete(f"/api/meetings/{mid}", headers=WEB).status_code == 200
    assert client.get(f"/api/meetings/{mid}").status_code == 404


def test_meeting_cards_carry_the_headline_and_the_voices(app_env):
    client, _, mid, _ = app_env
    plain = client.get("/api/meetings").json()["meetings"][0]
    assert not {"headline", "voices"} & set(plain)  # what MCP clients get stays as it was
    card = client.get("/api/meetings", params={"cards": 1}).json()["meetings"][0]
    assert card["headline"] is None and card | plain == card
    assert len(card["voices"]) == 80 and {"m", "t"} <= set(card["voices"])
    summary = client.post(f"/api/meetings/{mid}/summary", headers=WEB).json()["summary"]
    card = client.get("/api/meetings", params={"cards": 1}).json()["meetings"][0]
    assert card["headline"] == summary["points"][0]


def test_summary_endpoint_stores_and_returns_verified_items(app_env):
    client, _, mid, _ = app_env
    summary = client.post(f"/api/meetings/{mid}/summary", headers=WEB).json()["summary"]
    assert summary["decisions"][0]["timestamp"] == "01:10"
    assert summary["action_items"][0]["owner"] == "Олег"
    assert client.get(f"/api/meetings/{mid}").json()["summary"]["points"] == summary["points"]
    assert client.get("/api/meetings").json()["meetings"][0]["has_summary"] is True
    assert client.post("/api/meetings/999/summary", headers=WEB).status_code == 404


def test_audio_upload_becomes_a_meeting(app_env, stereo_wav, isolated_env):
    client, app, *_ = app_env
    with stereo_wav.open("rb") as fh:
        job = client.post(
            "/api/meetings/upload",
            headers=WEB,
            files={"file": ("call.wav", fh, "audio/wav")},
            data={"title": "Звонок", "split_stereo": "true"},
        ).json()["job"]
    app.state.jobs.wait_idle()
    done = client.get(f"/api/jobs/{job['id']}").json()["job"]
    assert done["state"] == "done", done
    meeting = client.get(f"/api/meetings/{done['result']['meeting_id']}").json()
    assert meeting["meeting"]["title"] == "Звонок"
    assert {s["label"] for s in meeting["segments"]} == {"Я", "Собеседник"}
    # The audio itself is deleted once transcribed: only the transcript is kept.
    assert list((isolated_env / "data" / "uploads").iterdir()) == []


def test_a_failed_audio_job_says_why_in_russian(app_env):
    client, app, *_ = app_env
    job = client.post(
        "/api/meetings/upload",
        headers=WEB,
        files={"file": ("call.wav", b"not audio", "audio/wav")},
    ).json()["job"]
    app.state.jobs.wait_idle()
    failed = client.get(f"/api/jobs/{job['id']}").json()["job"]
    assert failed["state"] == "error"
    assert failed["message"].startswith("Не удалось прочитать аудио (")


def test_audio_upload_rejects_other_types(app_env):
    client, *_ = app_env
    r = client.post(
        "/api/meetings/upload", headers=WEB, files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert r.status_code == 415


# -------------------------------------------------------------------- documents


def test_document_upload_list_view_delete(app_env):
    client, *_ = app_env
    body = (CORPUS / "docs" / "release_checklist.md").read_bytes()
    r = client.post(
        "/api/documents",
        headers=WEB,
        files={"file": ("../../etc/release_checklist.md", body, "text/markdown")},
    )
    doc = r.json()["document"]
    assert doc["name"] == "release_checklist.md" and doc["created"]  # no directory part kept
    again = client.post(
        "/api/documents", headers=WEB, files={"file": ("copy.md", body, "text/markdown")}
    ).json()["document"]
    assert not again["created"]
    listed = client.get("/api/documents").json()
    assert [d["name"] for d in listed["documents"]] == ["release_checklist.md"]
    assert listed["meetings_indexed"] == 1
    view = client.get(f"/api/documents/{doc['document_id']}").json()
    assert any("16:00" in c["text"] for c in view["chunks"])
    assert client.delete(f"/api/documents/{doc['document_id']}", headers=WEB).status_code == 200
    assert client.get(f"/api/documents/{doc['document_id']}").status_code == 404


def test_document_upload_limits(app_env, monkeypatch):
    client, *_ = app_env
    r = client.post("/api/documents", headers=WEB, files={"file": ("tool.exe", b"MZ", "x")})
    assert r.status_code == 415
    r = client.post(
        "/api/documents",
        headers=WEB,
        files={"file": ("bad.pdf", b"%PDF-1.7 broken", "application/pdf")},
    )
    assert r.status_code == 422
    assert r.json()["detail"] == "bad.pdf: файл повреждён, прочитать его не удалось"


# ------------------------------------------------------------------------- live


def test_live_replay_streams_events_and_resumes(app_env):
    client, app, mid, _ = app_env
    info = client.post(
        "/api/live/replay", headers=WEB, json={"meeting_id": mid, "speed": 60, "summarize": True}
    ).json()["session"]
    session = app.state.hub.get(info["id"])
    for _ in range(500):
        if session.state == "ended":
            break
        session.events_after(len(session.events), timeout=0.02)
    events = sse_events(client.get(f"/api/live/{info['id']}/events").text)
    kinds = [kind for _, kind, _ in events]
    assert kinds[0] == "status" and kinds[-1] == "status" and "summary" in kinds
    assert kinds.count("segment") == 13
    ids = [int(i) for i, _, _ in events]
    assert ids == list(range(1, len(ids) + 1))
    # Reconnect with Last-Event-ID: only what came after.
    tail = sse_events(
        client.get(f"/api/live/{info['id']}/events", headers={"Last-Event-ID": str(ids[-3])}).text
    )
    assert [int(i) for i, _, _ in tail] == ids[-2:]
    # Everything delivered and the session ended: 204 stops EventSource reconnecting.
    done = client.get(f"/api/live/{info['id']}/events", headers={"Last-Event-ID": str(ids[-1])})
    assert done.status_code == 204
    assert client.get("/api/live").json()["sessions"][0]["state"] == "ended"


def test_a_snapshot_opens_a_long_call_in_one_event(app_env):
    """F5 an hour into a call: one ``snapshot`` event instead of every event since the start,
    then the stream goes on from there; a reconnect never gets a second snapshot."""
    client, app, _, _ = app_env
    session = app.state.hub.create("Созвон", "agent")
    session.publish("status", {"state": "live", "title": "Созвон", "source": "agent"})
    for seq in range(1, 31):
        draft = StoredSegment(Channel.THEM, seq * 10.0, seq * 10.0 + 4, f"фраза {seq}", "")
        session.publish_segment(seq, draft, final=False)
        session.publish_segment(seq, draft, final=True)
    session.withdraw_segment(5)  # an echo taken back
    for i in range(7):
        session.publish("notice", {"level": "warning", "message": f"уведомление {i}"})
    covered = len(session.events)
    session.publish_segment(31, StoredSegment(Channel.ME, 400.0, 401.0, "ещё", ""), final=True)
    session.end(meeting_id=7)

    url = f"/api/live/{session.id}/events"
    events = sse_events(client.get(url + "?snapshot=1").text)
    assert [(i, kind) for i, kind, _ in events] == [(str(len(session.events)), "snapshot")]
    screen = events[0][2]
    assert len(screen["segments"]) == 30 and "фраза 5" not in [
        s["text"] for s in screen["segments"]
    ]
    assert [n["message"] for n in screen["notices"]] == [f"уведомление {i}" for i in range(2, 7)]
    assert (screen["state"], screen["meeting_id"]) == ("ended", 7)

    # A reconnect (Last-Event-ID) gets what came after the id it saw, never a snapshot.
    tail = sse_events(client.get(url + "?snapshot=1", headers={"Last-Event-ID": str(covered)}).text)
    assert [kind for _, kind, _ in tail] == ["segment", "status"]
    done = client.get(url + "?snapshot=1", headers={"Last-Event-ID": str(len(session.events))})
    assert done.status_code == 204
    # Without the parameter the stream is the whole log, as before.
    full = sse_events(client.get(url).text)
    assert [int(i) for i, _, _ in full] == list(range(1, len(session.events) + 1))


def test_a_snapshot_of_a_running_call_is_followed_by_new_events(app_env):
    import threading

    client, app, _, _ = app_env
    session = app.state.hub.create("Созвон", "agent")
    session.publish("status", {"state": "live", "title": "Созвон", "source": "agent"})
    session.publish_segment(1, StoredSegment(Channel.ME, 1.0, 2.0, "первая", ""), final=True)

    def later():
        session.publish_segment(2, StoredSegment(Channel.ME, 3.0, 4.0, "вторая", ""), final=True)
        session.end()

    timer = threading.Timer(0.3, later)
    timer.start()
    events = sse_events(client.get(f"/api/live/{session.id}/events?snapshot=1").text)
    timer.join()
    assert [(int(i), kind) for i, kind, _ in events] == [
        (2, "snapshot"),
        (3, "segment"),
        (4, "status"),
    ]
    assert [s["text"] for s in events[0][2]["segments"]] == ["первая"]


def test_live_errors(app_env):
    client, *_ = app_env
    assert client.post("/api/live/replay", headers=WEB, json={"meeting_id": 999}).status_code == 404
    assert (
        client.post(
            "/api/live/replay", headers=WEB, json={"meeting_id": 1, "speed": 1000}
        ).status_code
        == 422
    )
    assert client.get("/api/live/abcdef123456/events").status_code == 404


def test_question_during_live_cites_the_current_meeting(app_env):
    client, app, mid, llm = app_env
    session = app.state.hub.create("Планёрка мобильной команды", "replay", mid)
    from meeting_copilot.audio import Channel
    from meeting_copilot.transcripts import StoredSegment

    session.add_segment(
        StoredSegment(Channel.THEM, 60, 70, "Онбординг включаем на пять процентов", "x", "Олег")
    )
    llm.script[:] = [
        "Включаем на пять процентов [1].\nЦИТАТЫ:\n[1] «Онбординг включаем на пять процентов»"
    ]
    r = client.post(
        "/api/ask",
        headers=WEB,
        json={"question": "На сколько включаем онбординг?", "live_session_id": session.id},
    )
    answer = next(d for _, kind, d in sse_events(r.text) if kind == "answer")
    assert not answer["refused"]
    assert answer["citations"][0]["kind"] == "live"
    assert answer["citations"][0]["citation"].startswith("Текущая встреча «Планёрка")
    # The rules explain the live source to the model by this very name.
    assert answer["citations"][0]["citation"].startswith(f"{LIVE_SOURCE_TITLE} «")
    assert (
        client.post(
            "/api/ask", headers=WEB, json={"question": "?", "live_session_id": "ffffff000000"}
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/ask", headers=WEB, json={"question": "?", "live_session_id": "../etc"}
        ).status_code
        == 422
    )


def test_sse_ids_are_digits_only(app_env):
    client, app, mid, _ = app_env
    info = client.post(
        "/api/live/replay", headers=WEB, json={"meeting_id": mid, "speed": 60, "summarize": False}
    ).json()["session"]
    session = app.state.hub.get(info["id"])
    while session.state != "ended":
        session.events_after(len(session.events), timeout=0.05)
    raw = client.get(f"/api/live/{info['id']}/events").text
    assert all(
        re.fullmatch(r"id: \d+", line) for line in raw.splitlines() if line.startswith("id:")
    )
