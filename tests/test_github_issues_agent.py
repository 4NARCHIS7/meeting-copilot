"""Black-box acceptance tests for R5: Post-Call HITL GitHub Issues agent and hygiene invariants."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from meeting_copilot.agents.action_items import action_items_from_db
from meeting_copilot.agents.github_issues import (
    GitHubIssueError,
    IssueConflictError,
    confirm_and_create,
    generate_drafts,
    update_draft,
)
from meeting_copilot.api import create_app
from meeting_copilot.audio import Channel
from meeting_copilot.cli import main
from meeting_copilot.config import ConfigError, load_settings
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary, Term
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.store import reindex_meeting
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import Item, MeetingSummary, store_summary, summarize_meeting
from meeting_copilot.transcripts import StoredSegment, load_segments, save_meeting

BASE = "http://127.0.0.1:8765"
WEB = {"X-MC-Client": "web"}
REPO_ROOT = Path(__file__).parents[1]
TOKEN = "ghp_superSecretTokenValue1234567890"  # noqa: S105


def _seed_meeting_with_summary(
    settings,
    *,
    single_quote: str = "подготовлю миграцию до пятницы",
    adjacent_quote: str = "настрою алерты после релиза",
):
    conn = open_db(settings.db_path)
    mid = save_meeting(
        conn,
        title="Планёрка SRE ghp_titleSecret1234567890123456",
        source_name="sre.wav",
        duration_s=180.0,
        stt_engine="fake",
        language="ru",
        started_at="2026-12-12T10:00:00Z",
        segments=[
            StoredSegment(
                Channel.THEM,
                15.0,
                22.0,
                "подготовлю миграцию до пятницы, ключ sk-proj-secretOpenAIKey1234567890abcd",
                "подготовлю миграцию до пятницы",
                "Антон",
            ),
            StoredSegment(
                Channel.ME,
                40.0,
                44.0,
                "настрою алерты",
                "настрою алерты",
                None,
            ),
            StoredSegment(
                Channel.ME,
                45.0,
                49.0,
                "после релиза",
                "после релиза",
                None,
            ),
        ],
    )
    script = (
        "САММАРИ:\n- Согласовали план миграции.\n"
        "РЕШЕНИЯ:\n- нет\n"
        "ЗАДАЧИ:\n"
        f"- [00:15] Антон — подготовить миграцию sk-proj-secretOpenAIKey1234567890abcd; "
        f"срок: пятница | «{single_quote}»\n"
        f"- [00:40] Дежурный — настроить алерты; срок: после релиза | «{adjacent_quote}»\n"
    )
    summarize_meeting(conn, FakeLLM(script=[script]), mid, settings)
    conn.close()
    return mid


def test_draft_generation_locate_redaction_and_non_clobbering(isolated_env: Path):
    settings = load_settings(
        data_dir=isolated_env / "data",
        llm_provider="fake",
        github_token=TOKEN,
        github_repo="acme/copilot",
        github_default_labels="meeting-action, sre",
    )
    mid = _seed_meeting_with_summary(settings)

    # Also inject one unverified action item into stored summary to verify _locate drops it.
    conn = open_db(settings.db_path)
    raw = json.loads(
        conn.execute(
            "SELECT content FROM meeting_summaries WHERE meeting_id = ?", (mid,)
        ).fetchone()[0]
    )
    ms = MeetingSummary(
        points=raw["points"],
        decisions=[Item(**d) for d in raw["decisions"]],
        action_items=[
            *[Item(**a) for a in raw["action_items"]],
            Item(
                text="выдуманная задача",
                quote="этой фразы не было на созвоне",
                t_start=99.0,
                owner="Никто",
            ),
        ],
    )
    conn.execute(
        "UPDATE meeting_summaries SET content = ? WHERE meeting_id = ?", (ms.to_json(), mid)
    )
    conn.commit()

    drafts, skipped = generate_drafts(conn, mid, settings)
    assert skipped == 1  # the invented one, and the caller says so
    assert len(drafts) == 2
    assert drafts[0]["status"] == "draft"
    assert drafts[0]["labels"] == ["meeting-action", "sre"]
    assert drafts[0]["repo"] == "acme/copilot"
    assert "[00:15]" in drafts[0]["body"]
    assert "[00:40]" in drafts[1]["body"]  # adjacent-utterance quote starts at first segment
    assert "sk-proj-" not in drafts[0]["title"] and "sk-proj-" not in drafts[0]["body"]
    assert "ghp_" not in drafts[0]["body"]
    assert "[REDACTED]" in drafts[0]["title"] and "[REDACTED]" in drafts[0]["body"]

    # Edit draft #1 and re-run generate_drafts -> edits must NOT be clobbered.
    conn.execute(
        "UPDATE action_item_issues SET title = 'Edited Title' WHERE id = ?", (drafts[0]["id"],)
    )
    conn.commit()
    again, _ = generate_drafts(conn, mid, settings)
    assert again[0]["title"] == "Edited Title"
    conn.close()


def test_hitl_preview_edit_confirm_idempotency_and_rollback_api(isolated_env: Path):
    settings = load_settings(
        data_dir=isolated_env / "data",
        llm_provider="fake",
        github_token=TOKEN,
        github_repo="acme/copilot",
        github_api_url="https://api.github.example///",
    )
    mid = _seed_meeting_with_summary(settings)

    calls: list[tuple[str, str, dict | None, dict[str, str]]] = []
    fail_close = {"flag": False}

    def gh_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, str(request.url), body, dict(request.headers)))
        assert request.headers.get("authorization") == f"Bearer {TOKEN}"
        assert request.headers.get("accept") == "application/vnd.github+json"
        assert request.headers.get("x-github-api-version") == "2022-11-28"

        if (
            request.method == "POST"
            and str(request.url) == "https://api.github.example/repos/acme/other/issues"
        ):
            return httpx.Response(
                201,
                json={"number": 42, "html_url": "https://github.com/acme/other/issues/42"},
            )
        if request.method == "POST" and str(request.url).endswith("/issues/42/comments"):
            return httpx.Response(201, json={"id": 1001})
        if request.method == "PATCH" and str(request.url).endswith("/issues/42"):
            if fail_close["flag"]:
                return httpx.Response(502, json={"message": f"upstream error echoing {TOKEN}"})
            return httpx.Response(200, json={"state": "closed"})
        return httpx.Response(404, json={"message": "unexpected"})

    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM())
    app.state.github_client = httpx.Client(transport=httpx.MockTransport(gh_handler))
    client = TestClient(app, base_url=BASE)

    # 1. Generate drafts
    draft_resp = client.post(f"/api/meetings/{mid}/issues/drafts", headers=WEB)
    assert draft_resp.status_code == 200
    issue_id = draft_resp.json()["issues"][0]["id"]

    # 2. Preview & edit (PATCH)
    patch_resp = client.patch(
        f"/api/issues/{issue_id}",
        headers=WEB,
        json={
            "title": "Подготовить миграцию БД",
            "body": "Описание с токеном " + TOKEN,
            "labels": ["backend", "urgent"],
            "repo": "acme/other",
        },
    )
    assert patch_resp.status_code == 200
    edited = patch_resp.json()["issue"]
    assert edited["title"] == "Подготовить миграцию БД"
    assert "[REDACTED]" in edited["body"] and TOKEN not in edited["body"]
    assert edited["labels"] == ["backend", "urgent"]
    assert edited["repo"] == "acme/other"

    # 3. Confirmation gate: confirm=False -> 422, no GitHub API call
    assert (
        client.post(
            f"/api/issues/{issue_id}/confirm", headers=WEB, json={"confirm": False}
        ).status_code
        == 422
    )
    assert calls == []

    # 4. Confirm=True -> creates issue #42 (trailing slash normalized on MC_GITHUB_API_URL)
    conf1 = client.post(f"/api/issues/{issue_id}/confirm", headers=WEB, json={"confirm": True})
    assert conf1.status_code == 200
    d1 = conf1.json()
    assert d1["already_created"] is False
    assert d1["issue"]["status"] == "created"
    assert d1["issue"]["issue_number"] == 42
    assert d1["issue"]["issue_url"] == "https://github.com/acme/other/issues/42"
    assert len(calls) == 1

    # 5. Editing a created issue is refused with 409
    assert (
        client.patch(f"/api/issues/{issue_id}", headers=WEB, json={"title": "Nope"}).status_code
        == 409
    )

    # 6. SQLite idempotency: second confirm returns stored issue without calling GitHub API
    conf2 = client.post(f"/api/issues/{issue_id}/confirm", headers=WEB, json={"confirm": True})
    assert conf2.status_code == 200
    assert conf2.json()["already_created"] is True
    assert conf2.json()["issue"]["issue_number"] == 42
    assert len(calls) == 1

    # 7. Partial rollback failure (step 2 PATCH fails) keeps status='created' for retry
    fail_close["flag"] = True
    rb_fail = client.post(
        f"/api/issues/{issue_id}/rollback",
        headers=WEB,
        json={"confirm": True, "reason": "дубль"},
    )
    assert rb_fail.status_code == 502
    assert TOKEN not in rb_fail.text
    issues_after_fail = client.get(f"/api/meetings/{mid}/issues").json()["issues"]
    row = next(i for i in issues_after_fail if i["id"] == issue_id)
    assert row["status"] == "created"
    assert row["error_message"] and TOKEN not in row["error_message"]

    # 8. Successful rollback: comment + PATCH closed -> rolled_back, and idempotent repeat
    fail_close["flag"] = False
    rb_ok = client.post(
        f"/api/issues/{issue_id}/rollback",
        headers=WEB,
        json={"confirm": True, "reason": "создано по ошибке"},
    )
    assert rb_ok.status_code == 200
    assert rb_ok.json()["already_rolled_back"] is False
    assert rb_ok.json()["issue"]["status"] == "rolled_back"
    assert calls[-1][0] == "PATCH"
    assert calls[-1][2] == {"state": "closed", "state_reason": "not_planned"}

    rb_again = client.post(
        f"/api/issues/{issue_id}/rollback",
        headers=WEB,
        json={"confirm": True, "reason": "повтор"},
    )
    assert rb_again.status_code == 200 and rb_again.json()["already_rolled_back"] is True


def test_atomic_creating_claim_prevents_concurrent_duplicate_issues(isolated_env: Path):
    settings = load_settings(
        data_dir=isolated_env / "data",
        llm_provider="fake",
        github_token=TOKEN,
        github_repo="acme/copilot",
    )
    mid = _seed_meeting_with_summary(settings)
    conn = open_db(settings.db_path)
    issue_id = generate_drafts(conn, mid, settings)[0][0]["id"]
    conn.close()

    entered_http = threading.Event()
    release_http = threading.Event()
    github_calls = 0
    calls_lock = threading.Lock()

    def slow_gh(request: httpx.Request) -> httpx.Response:
        nonlocal github_calls
        with calls_lock:
            github_calls += 1
        entered_http.set()
        assert release_http.wait(5.0)
        return httpx.Response(
            201,
            json={"number": 77, "html_url": "https://github.com/acme/copilot/issues/77"},
        )

    results: list[tuple[str, object]] = []

    def worker(idx: int) -> None:
        c = open_db(settings.db_path)
        http = httpx.Client(transport=httpx.MockTransport(slow_gh))
        try:
            if idx == 1:
                assert entered_http.wait(5.0)
            res = confirm_and_create(c, issue_id, settings, confirm=True, client=http)
            results.append(("ok", res))
        except Exception as exc:  # noqa: BLE001
            results.append(("err", exc))
        finally:
            http.close()
            c.close()

    t1 = threading.Thread(target=worker, args=(0,))
    t2 = threading.Thread(target=worker, args=(1,))
    t1.start()
    t2.start()
    assert entered_http.wait(5.0)
    # Wait briefly for t2 to observe 'creating' (or hit the in-process lock then observe 'created'),
    # and also verify a direct SQLite status='creating' check rejects any concurrent confirm.
    t2.join(timeout=0.1)
    release_http.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert github_calls == 1
    assert any(kind == "ok" for kind, _ in results)

    # Explicitly verify SQLite 'creating' state rejects confirm_and_create with IssueConflictError
    conn2 = open_db(settings.db_path)
    conn2.execute("UPDATE action_item_issues SET status = 'creating' WHERE id = ?", (issue_id,))
    conn2.commit()
    with pytest.raises(IssueConflictError):
        confirm_and_create(
            conn2,
            issue_id,
            settings,
            confirm=True,
            client=httpx.Client(transport=httpx.MockTransport(slow_gh)),
        )
    assert github_calls == 1
    conn2.close()


def test_secret_str_never_logged_or_leaked_on_errors(isolated_env: Path, caplog):
    caplog.set_level(logging.DEBUG)
    settings = load_settings(
        data_dir=isolated_env / "data",
        llm_provider="fake",
        github_token=TOKEN,
        github_repo="acme/copilot",
    )
    mid = _seed_meeting_with_summary(settings)
    conn = open_db(settings.db_path)
    issue_id = generate_drafts(conn, mid, settings)[0][0]["id"]

    def leaky_error_gh(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": f"failed with Bearer {TOKEN}"})

    client = httpx.Client(transport=httpx.MockTransport(leaky_error_gh))
    with pytest.raises(GitHubIssueError) as exc_info:
        confirm_and_create(conn, issue_id, settings, confirm=True, client=client)

    assert TOKEN not in str(exc_info.value)
    assert TOKEN not in caplog.text
    row = conn.execute(
        "SELECT status, error_message FROM action_item_issues WHERE id = ?", (issue_id,)
    ).fetchone()
    assert row["status"] == "failed"
    assert row["error_message"] and TOKEN not in row["error_message"]
    assert TOKEN not in repr(settings)
    conn.close()


def test_issues_completely_disabled_in_demo_mode(monkeypatch, isolated_env: Path, capsys):
    settings = load_settings(
        mode="demo",
        demo_secret="demo-secret-" + "q" * 32,
        data_dir=isolated_env / "data",
        llm_provider="fake",
    )
    client = TestClient(create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM()), base_url=BASE)
    assert client.get("/api/action-items").status_code == 404
    assert client.get("/api/meetings/1/issues").status_code == 404
    assert client.post("/api/meetings/1/issues/drafts", headers=WEB).status_code == 404
    assert client.patch("/api/issues/1", headers=WEB, json={"title": "x"}).status_code == 404
    assert (
        client.post("/api/issues/1/confirm", headers=WEB, json={"confirm": True}).status_code == 404
    )
    assert (
        client.post("/api/issues/1/rollback", headers=WEB, json={"confirm": True}).status_code
        == 404
    )

    monkeypatch.setenv("MC_MODE", "demo")
    monkeypatch.setenv("MC_DEMO_SECRET", "demo-secret-" + "q" * 32)
    monkeypatch.setenv("MC_DATA_DIR", str(isolated_env / "data"))
    assert main(["issues", "list"]) == 2
    assert "demo mode" in capsys.readouterr().err


def test_cli_issues_workflow(monkeypatch, isolated_env: Path, capsys):
    monkeypatch.setenv("MC_DATA_DIR", str(isolated_env / "data"))
    monkeypatch.setenv("MC_LLM_PROVIDER", "fake")
    monkeypatch.setenv("MC_GITHUB_TOKEN", TOKEN)
    monkeypatch.setenv("MC_GITHUB_REPO", "acme/copilot")
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    mid = _seed_meeting_with_summary(settings)

    def mock_gh(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and str(request.url).endswith("/issues"):
            return httpx.Response(
                201, json={"number": 9, "html_url": "https://github.com/acme/copilot/issues/9"}
            )
        if request.method == "POST" and str(request.url).endswith("/comments"):
            return httpx.Response(201, json={"id": 1})
        return httpx.Response(200, json={"state": "closed"})

    orig_client = httpx.Client
    monkeypatch.setattr(
        "meeting_copilot.agents.github_issues.httpx.Client",
        lambda **_kw: orig_client(transport=httpx.MockTransport(mock_gh)),
    )

    assert main(["issues", "draft", str(mid)]) == 0
    assert main(["issues", "list", "--meeting", str(mid)]) == 0
    assert main(["issues", "edit", "1", "--title", "CLI Edited", "--labels", "ops,bug"]) == 0
    # Interactive prompt declined -> exit 1
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert main(["issues", "confirm", "1"]) == 1
    # Confirmed with --yes -> exit 0
    assert main(["issues", "confirm", "1", "--yes"]) == 0
    assert main(["issues", "rollback", "1", "--reason", "test", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "#9" in out and "[rolled_back]" in out


def test_static_prohibitions_no_linear_jira_no_polling_no_stealth():
    # 1. No Linear or Jira agent integration code in src/
    src_dir = REPO_ROOT / "src" / "meeting_copilot"
    for py_file in src_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        assert "jira" not in content, f"Unexpected Jira reference in {py_file}"
        assert not re.search(r"linear[._/\-\s]?(api|issue|client|token)", content), (
            f"Unexpected Linear reference in {py_file}"
        )

    # 2. No background LLM polling for «Сверить с прошлыми решениями» in web/ask.mjs
    ask_js = (src_dir / "web" / "ask.mjs").read_text(encoding="utf-8")
    assert "Сверить с прошлыми решениями" in ask_js
    assert "setInterval" not in ask_js
    assert "setTimeout" not in ask_js

    # 3. No stealth/cheat features in src/ or agent/Sources/
    for root in (src_dir, REPO_ROOT / "agent" / "Sources"):
        for file_path in root.rglob("*"):
            if file_path.is_file() and file_path.suffix in {".py", ".mjs", ".swift"}:
                text = file_path.read_text(encoding="utf-8")
                assert "sharingType = .none" not in text, f"Stealth sharingType in {file_path}"
                assert "One-Shot 20s" not in text, f"Stealth feature in {file_path}"


class _GitHub:
    """A repository on a fake GitHub: issues it made, and how the next create answers."""

    def __init__(self) -> None:
        self.issues: list[dict] = []
        self.posts = 0
        self.lookups = 0
        self.lose_answer = False  # make the issue, then time out before answering

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            self.lookups += 1
            assert request.url.params["state"] == "all" and request.url.params["since"]
            return httpx.Response(200, json=list(reversed(self.issues)))
        self.posts += 1
        number = 100 + len(self.issues)
        issue = {
            "number": number,
            "html_url": f"https://github.com/acme/copilot/issues/{number}",
            "body": json.loads(request.content)["body"],
        }
        self.issues.append(issue)
        if self.lose_answer:
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(201, json=issue)


def _draft(isolated_env: Path):
    settings = load_settings(
        data_dir=isolated_env / "data",
        llm_provider="fake",
        github_token=TOKEN,
        github_repo="acme/copilot",
    )
    mid = _seed_meeting_with_summary(settings)
    conn = open_db(settings.db_path)
    return settings, conn, generate_drafts(conn, mid, settings)[0][0]


def test_a_retry_finds_the_issue_whose_answer_was_lost(isolated_env: Path):
    settings, conn, draft = _draft(isolated_env)
    gh = _GitHub()
    client = httpx.Client(transport=httpx.MockTransport(gh))
    gh.lose_answer = True
    with pytest.raises(GitHubIssueError):
        confirm_and_create(conn, draft["id"], settings, confirm=True, client=client)
    assert gh.posts == 1 and gh.lookups == 0  # a first attempt does not look
    assert f"<!-- meeting-copilot task {draft['task_key']} -->" in gh.issues[0]["body"]

    gh.lose_answer = False
    res = confirm_and_create(conn, draft["id"], settings, confirm=True, client=client)
    assert gh.posts == 1 and gh.lookups == 1  # found by its marker, not made again
    assert (res["issue"]["status"], res["issue"]["issue_number"]) == ("created", 100)
    conn.close()


def test_a_draft_stuck_creating_can_be_confirmed_again_after_a_while(isolated_env: Path):
    settings, conn, draft = _draft(isolated_env)
    gh = _GitHub()
    client = httpx.Client(transport=httpx.MockTransport(gh))
    conn.execute("UPDATE action_item_issues SET status = 'creating' WHERE id = ?", (draft["id"],))
    conn.commit()
    with pytest.raises(IssueConflictError):  # it may still be on its way
        confirm_and_create(conn, draft["id"], settings, confirm=True, client=client)

    # The server stopped mid-request three minutes ago: nothing reached GitHub.
    conn.execute(
        "UPDATE action_item_issues"
        " SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-3 minutes') WHERE id = ?",
        (draft["id"],),
    )
    conn.commit()
    res = confirm_and_create(conn, draft["id"], settings, confirm=True, client=client)
    assert gh.lookups == 1 and gh.posts == 1
    assert res["issue"]["status"] == "created"
    conn.close()


def test_the_token_is_never_sent_over_plain_http(isolated_env: Path):
    with pytest.raises(ConfigError, match="must be https"):
        load_settings(data_dir=isolated_env, github_api_url="http://api.github.com")
    local = load_settings(data_dir=isolated_env, github_api_url="http://127.0.0.1:9000")
    assert local.github_api_url == "http://127.0.0.1:9000"  # a test server on this machine


# ------------------------------------------------------------- a new summary, a new glossary


def _task(text: str, quote: str, t_start: float, owner: str | None = "Антон") -> Item:
    return Item(text=text, quote=quote, t_start=t_start, owner=owner)


def _summarized(conn, mid: int, *tasks: Item) -> None:
    summary = MeetingSummary(points=["Итог"], action_items=list(tasks))
    assert store_summary(conn, mid, summary, workspace="shared")


@pytest.fixture
def call(isolated_env: Path):
    """A meeting without a summary, and what the drafts need."""
    settings = load_settings(
        data_dir=isolated_env / "data",
        llm_provider="fake",
        github_token=TOKEN,
        github_repo="acme/copilot",
    )
    conn = open_db(settings.db_path)
    said = [
        (10.0, "Антон", "Регресс беру я, начну в среду"),
        (20.0, "Ирина", "Антон, пришли отчёт, а я подниму кубернетис к пятнице"),
        (30.0, "Антон", "Хорошо, договорились"),
        (300.0, "Антон", "Итого: регресс на мне, отчёт до пятницы"),
    ]
    mid = save_meeting(
        conn,
        title="Планёрка",
        source_name=None,
        duration_s=310.0,
        stt_engine="fake",
        language="ru",
        segments=[StoredSegment(Channel.THEM, t, t + 8, x, x, who) for t, who, x in said],
    )
    yield settings, conn, mid
    conn.close()


def _titles(drafts: list[dict]) -> list[str]:
    return [d["title"] for d in drafts]


def test_a_new_summary_does_not_add_a_second_draft_for_a_task(call):
    settings, conn, mid = call
    _summarized(
        conn,
        mid,
        _task("регресс", "Регресс беру я", 10.0),
        _task("отчёт", "пришли отчёт", 20.0),
        _task("Kubernetes", "я подниму кубернетис", 20.0, "Ирина"),
        _task("созвониться", "Хорошо, договорились", 30.0),
    )
    first, _ = generate_drafts(conn, mid, settings)
    regress, report, _k8s, _sync = first
    update_draft(conn, regress["id"], title="Мой заголовок")
    gh = httpx.Client(transport=httpx.MockTransport(_GitHub()))
    confirm_and_create(conn, report["id"], settings, confirm=True, client=gh)

    _summarized(  # the same three tasks in other words, and the last one is gone
        conn,
        mid,
        _task("провести регрессионное тестирование", "Регресс беру я, начну в среду", 10.0),
        _task("отправить отчёт о нагрузке", "Антон, пришли отчёт", 20.0),
        _task("поднять кластер к пятнице", "подниму кубернетис к пятнице", 20.0, "Ирина"),
    )
    second, skipped = generate_drafts(conn, mid, settings)
    assert skipped == 0
    assert [d["id"] for d in second] == [d["id"] for d in first[:3]]
    assert _titles(second) == [
        "Мой заголовок",
        "[Антон] отчёт",
        "[Ирина] поднять кластер к пятнице",
    ]
    assert "к пятнице»" in second[2]["body"]  # nobody touched it: it follows the summary
    assert second[1]["status"] == "created"
    # The tasks of the new summary know their drafts (GET /api/action-items, MCP).
    items = action_items_from_db(conn, meeting_id=mid)["items"]
    assert [i["status"] for i in items] == ["draft", "created", "draft"]
    assert generate_drafts(conn, mid, settings)[0] == second  # and again: nothing changes


def test_different_tasks_from_one_reply_keep_their_own_drafts(call):
    settings, conn, mid = call
    reply = "Антон, пришли отчёт, а я подниму кубернетис к пятнице"
    _summarized(conn, mid, _task("прислать отчёт", reply, 20.0))
    (report,), _ = generate_drafts(conn, mid, settings)
    update_draft(conn, report["id"], body="Мой текст")
    _summarized(
        conn,
        mid,
        _task("поднять Kubernetes", reply, 20.0, "Ирина"),
        _task("отчёт", reply, 20.0),
    )
    drafts, _ = generate_drafts(conn, mid, settings)
    assert _titles(drafts) == ["[Ирина] поднять Kubernetes", "[Антон] прислать отчёт"]
    assert drafts[1]["id"] == report["id"] and drafts[1]["body"] == "Мой текст"


def test_a_task_quoted_from_another_moment_keeps_its_draft_by_its_title(call):
    settings, conn, mid = call
    _summarized(conn, mid, _task("провести регресс", "Регресс беру я", 10.0))
    (before,), _ = generate_drafts(conn, mid, settings)
    _summarized(conn, mid, _task("провести регресс.", "Итого: регресс на мне", 300.0))
    (after,), _ = generate_drafts(conn, mid, settings)
    assert after["id"] == before["id"] and "[05:00]" in after["body"]


def test_a_failed_draft_keeps_the_marker_that_may_be_on_github(call):
    """The first request reached GitHub, its answer was lost. A new summary must not make the
    retry look for another marker, and create the issue twice."""
    settings, conn, mid = call
    _summarized(conn, mid, _task("регресс", "Регресс беру я", 10.0))
    (draft,), _ = generate_drafts(conn, mid, settings)
    gh = _GitHub()
    client = httpx.Client(transport=httpx.MockTransport(gh))
    gh.lose_answer = True
    with pytest.raises(GitHubIssueError):
        confirm_and_create(conn, draft["id"], settings, confirm=True, client=client)
    _summarized(conn, mid, _task("регрессионное тестирование", "Регресс беру я", 10.0))
    (again,), _ = generate_drafts(conn, mid, settings)
    assert (again["id"], again["status"]) == (draft["id"], "failed")
    confirm_and_create(conn, draft["id"], settings, confirm=True, client=client)
    assert gh.posts == 1


def test_drafts_survive_a_glossary_applied_after_the_summary(call):
    """«Переиндексировать» rewrites terms in the transcript, the summary keeps quoting the
    words as they were: they were said all the same."""
    settings, conn, mid = call
    quotes = ("Регресс беру я, начну в среду", "а я подниму кубернетис к пятнице")
    glossary = Glossary([Term("Kubernetes", ("кубернетис",))])
    reindex_meeting(conn, FakeEmbedder(), mid, glossary=glossary)
    _summarized(
        conn,
        mid,
        _task("регресс", quotes[0], 10.0),
        _task("k8s", quotes[1].replace("кубернетис", "Kubernetes"), 20.0, "Ирина"),
        _task("придумать", "этого никто не говорил", 30.0),
    )
    # Now other terms: the first quote is only in the raw text, the second one in neither.
    glossary = Glossary([Term("regression", ("регресс",)), Term("K8s", ("кубернетис",))])
    reindex_meeting(conn, FakeEmbedder(), mid, glossary=glossary)
    text = " ".join(s.text for s in load_segments(conn, mid))
    assert "regression" in text and "K8s" in text and "Kubernetes" not in text

    client = TestClient(create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM()), base_url=BASE)
    r = client.post(f"/api/meetings/{mid}/issues/drafts", headers=WEB).json()
    assert _titles(r["issues"]) == ["[Антон] регресс", "[Ирина] k8s"]
    assert "[00:20]" in r["issues"][1]["body"]
    assert r["skipped"] == 1  # the invented one is still refused, and the caller says so


def test_drafts_made_before_the_task_was_stored_are_found_by_title(call):
    settings, conn, mid = call
    _summarized(conn, mid, _task("провести регресс", "Регресс беру я", 10.0))
    (old,), _ = generate_drafts(conn, mid, settings)
    conn.execute("UPDATE action_item_issues SET t_start = NULL, quote = NULL, owner = NULL")
    conn.commit()
    _summarized(conn, mid, _task("провести регресс до среды", "Регресс беру я", 10.0))
    (new,), _ = generate_drafts(conn, mid, settings)
    assert new["id"] == old["id"] and new["title"] == "[Антон] провести регресс до среды"
