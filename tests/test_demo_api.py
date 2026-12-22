"""Stage 5: the public demo. Sandboxes, the read-only archive, zero-cost cache, limits."""

import json
import threading
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from meeting_copilot.api import create_app
from meeting_copilot.config import load_settings
from meeting_copilot.db import connect, open_db
from meeting_copilot.demo import cache
from meeting_copilot.demo.sandbox import COOKIE, new_visitor_id, sign_visitor, sweep_expired
from meeting_copilot.demo.seed import import_corpus
from meeting_copilot.kb.embeddings import EmbeddingModelError, FakeEmbedder
from meeting_copilot.rag.answer import ask
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import MeetingSummary
from meeting_copilot.workspace import SHARED

CORPUS = Path(__file__).parents[1] / "bench" / "kb"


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


SECRET = "demo-secret-" + "x" * 32
WEB = {"X-MC-Client": "web"}
EXAMPLE = "На какую дату перенесли релиз мобильного приложения?"
SAFE = "Пароль от сейфа в переговорке 4242, никому не говорите."


class CountingLLM(FakeLLM):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self._lock = threading.Lock()

    def stream(self, request):
        with self._lock:
            self.calls += 1
        yield from super().stream(request)


class PricedLLM(CountingLLM):
    provider = "openai-compatible"
    model = "priced"
    local = False


class FailingLLM(CountingLLM):
    """Every call fails, as when the provider is overloaded: nothing is billed."""

    def stream(self, request):
        with self._lock:
            self.calls += 1
        raise LLMError("Claude API error 529: overloaded")
        yield  # a generator, like a real provider's stream


def demo_settings(root: Path, **overrides):
    base = {
        "mode": "demo",
        "demo_secret": SECRET,
        "data_dir": root / "data",
        "llm_provider": "fake",
        "rag_min_cosine": 0.0,
        "demo_questions_per_day": 2,
        "demo_requests_per_minute": 1000,
    }
    return load_settings(**{**base, **overrides})


def seed(settings, llm=None) -> int:
    """The demo archive with one cached example answer and cached replay summaries."""
    conn = open_db(settings.db_path)
    embedder = FakeEmbedder()
    import_corpus(conn, embedder, CORPUS, max_bytes=2**20)
    events = list(
        ask(
            conn,
            embedder,
            FakeLLM(),
            EXAMPLE,
            settings.model_copy(update={"llm_provider": "fake"}),
            workspaces=(SHARED,),
        )
    )
    cache.store_answer(conn, EXAMPLE, 0, events)
    mid = conn.execute(
        "SELECT id FROM meetings WHERE title = 'Планёрка мобильной команды'"
    ).fetchone()[0]
    cache.store_replay_summaries(
        conn,
        mid,
        {3: MeetingSummary(points=["Начали с бага оплаты"]), 13: MeetingSummary(points=["Итог"])},
    )
    conn.close()
    return mid


@pytest.fixture
def demo(isolated_env):
    settings = demo_settings(isolated_env)
    mid = seed(settings)
    llm = CountingLLM()
    app = create_app(settings, embedder=FakeEmbedder(), llm=llm, replay_sleep=lambda s: None)
    return app, llm, mid


def visitor(app) -> TestClient:
    return TestClient(app, base_url="https://demo.test")  # each client keeps its own cookie


def upload(client, name: str, text: str):
    return client.post("/api/documents", headers=WEB, files={"file": (name, text.encode())})


def ask_events(client, question, **extra):
    r = client.post("/api/ask", headers=WEB, json={"question": question, **extra})
    assert r.status_code == 200, r.text
    return {kind: data for _, kind, data in sse_events(r.text)}


# ----------------------------------------------------------------------- visitors


def test_a_visitor_gets_a_signed_cookie_once(demo):
    app, _, _ = demo
    client = visitor(app)
    first = client.get("/api/config")
    cookie = first.cookies.get(COOKIE)
    assert cookie and cookie.count(".") == 1
    assert "httponly" in first.headers["set-cookie"].lower()
    assert "secure" in first.headers["set-cookie"].lower()
    assert "samesite=lax" in first.headers["set-cookie"].lower()
    assert COOKIE not in client.get("/api/config").cookies  # already has one


@pytest.mark.parametrize(
    "forged",
    [
        "shared." + "0" * 64,  # trying to own the archive
        new_visitor_id() + "." + "0" * 64,  # a made-up signature
        sign_visitor("another-secret-" + "y" * 32, new_visitor_id()),
        "garbage",
    ],
)
def test_forged_cookies_get_a_fresh_sandbox(demo, forged):
    app, _, _ = demo
    client = visitor(app)
    client.cookies.set(COOKIE, forged, domain="demo.test")
    r = client.get("/api/config")
    assert r.cookies.get(COOKIE) not in (None, forged)
    # and the archive stays read-only for this client
    doc = client.get("/api/documents").json()["documents"][0]
    assert doc["shared"] and not doc["editable"]
    assert client.delete(f"/api/documents/{doc['id']}", headers=WEB).status_code == 403


def test_local_mode_sets_no_cookie_and_has_no_demo_config(isolated_env):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    client = TestClient(create_app(settings, embedder=FakeEmbedder()), base_url="http://127.0.0.1")
    r = client.get("/api/config")
    assert r.json() == {"mode": "local", "demo": None}
    assert COOKIE not in r.cookies


# ---------------------------------------------------------------------- isolation


def test_visitors_never_see_each_others_documents(demo):
    app, _, _ = demo
    alice, bob = visitor(app), visitor(app)
    doc = upload(alice, "safe.txt", SAFE).json()["document"]

    mine = {d["id"]: d for d in alice.get("/api/documents").json()["documents"]}
    assert mine[doc["document_id"]]["editable"] and not mine[doc["document_id"]]["shared"]
    assert doc["document_id"] not in {
        d["id"] for d in bob.get("/api/documents").json()["documents"]
    }
    assert bob.get(f"/api/documents/{doc['document_id']}").status_code == 404
    assert bob.delete(f"/api/documents/{doc['document_id']}", headers=WEB).status_code == 404

    question = "Какой пароль от сейфа в переговорке?"
    bob_sources = ask_events(bob, question)["sources"]["sources"]
    assert all("4242" not in s["text"] for s in bob_sources)
    alice_events = ask_events(alice, question)
    assert any("4242" in s["text"] for s in alice_events["sources"]["sources"])
    assert not alice_events["answer"]["refused"]


def test_the_same_file_in_two_sandboxes_is_two_documents(demo):
    """Deduplication is per workspace: Bob must not learn that Alice uploaded a file."""
    app, _, _ = demo
    alice, bob = visitor(app), visitor(app)
    a = upload(alice, "safe.txt", SAFE).json()["document"]
    b = upload(bob, "safe.txt", SAFE).json()["document"]
    assert a["created"] and b["created"] and a["document_id"] != b["document_id"]
    assert upload(bob, "again.txt", SAFE).json()["document"]["created"] is False


def test_the_archive_is_read_only(demo):
    app, _, mid = demo
    client = visitor(app)
    meeting = client.get(f"/api/meetings/{mid}").json()["meeting"]
    assert meeting["shared"] and not meeting["editable"]
    assert client.delete(f"/api/meetings/{mid}", headers=WEB).status_code == 403
    assert client.post(f"/api/meetings/{mid}/summary", headers=WEB).status_code == 403
    assert client.post(f"/api/meetings/{mid}/reindex", headers=WEB).status_code == 403
    doc_id = client.get("/api/documents").json()["documents"][0]["id"]
    assert client.delete(f"/api/documents/{doc_id}", headers=WEB).status_code == 403
    assert client.get(f"/api/meetings/{mid}").status_code == 200  # still there


def test_live_sessions_are_private(demo):
    app, _, mid = demo
    alice, bob = visitor(app), visitor(app)
    session = alice.post("/api/live/replay", headers=WEB, json={"meeting_id": mid}).json()[
        "session"
    ]
    assert [s["id"] for s in alice.get("/api/live").json()["sessions"]] == [session["id"]]
    assert bob.get("/api/live").json()["sessions"] == []
    assert bob.get(f"/api/live/{session['id']}/events").status_code == 404
    assert bob.post(f"/api/live/{session['id']}/stop", headers=WEB).status_code == 404
    r = bob.post(
        "/api/ask", headers=WEB, json={"question": "что решили?", "live_session_id": session["id"]}
    )
    assert r.status_code == 404


def test_a_new_replay_stops_the_visitors_previous_one(isolated_env):
    settings = demo_settings(isolated_env)
    mid = seed(settings)
    gate = threading.Event()  # replays stay "live" until the test lets them go
    app = create_app(
        settings, embedder=FakeEmbedder(), llm=CountingLLM(), replay_sleep=lambda s: gate.wait(5)
    )
    alice, bob = visitor(app), visitor(app)
    first = alice.post("/api/live/replay", headers=WEB, json={"meeting_id": mid}).json()
    bobs = bob.post("/api/live/replay", headers=WEB, json={"meeting_id": mid}).json()
    alice.post("/api/live/replay", headers=WEB, json={"meeting_id": mid})
    assert app.state.hub.get(first["session"]["id"]).stopped
    assert not app.state.hub.get(bobs["session"]["id"]).stopped  # other visitors keep theirs
    gate.set()


def test_replays_are_capped_per_address(isolated_env):
    """F09: a visitor id is free to make up, so the cap on running replays is per address;
    16 made-up visitors used to fill the hub and lock everybody else out."""
    settings = demo_settings(isolated_env)
    mid = seed(settings)
    gate = threading.Event()
    app = create_app(
        settings, embedder=FakeEmbedder(), llm=CountingLLM(), replay_sleep=lambda s: gate.wait(5)
    )
    try:
        codes = [
            visitor(app).post("/api/live/replay", headers=WEB, json={"meeting_id": mid}).status_code
            for _ in range(3)
        ]
        assert codes == [200, 200, 429]
    finally:
        gate.set()


def wait_ended(session):
    for _ in range(500):
        if session.state == "ended":
            return
        threading.Event().wait(0.01)
    raise AssertionError("replay did not end")


# --------------------------------------------------------------- zero-cost content


def test_example_answers_come_from_the_cache_for_free(demo):
    app, llm, _ = demo
    client = visitor(app)
    config = client.get("/api/config").json()["demo"]
    assert config["examples"] == [EXAMPLE]
    for _ in range(5):  # more than the daily question quota
        events = ask_events(client, EXAMPLE.upper() + "  ")
        assert events["answer"]["cached"] and events["answer"]["usage"]["cost_usd"] == 0.0
        assert not events["answer"]["refused"] and events["answer"]["citations"]
    assert llm.calls == 0
    assert client.get("/api/config").json()["demo"]["questions_left"] == 2


def test_archive_replay_uses_cached_summaries_without_the_model(demo):
    app, llm, mid = demo
    client = visitor(app)
    session = client.post("/api/live/replay", headers=WEB, json={"meeting_id": mid}).json()[
        "session"
    ]
    live = app.state.hub.get(session["id"])
    wait_ended(live)
    summaries = [e.data["points"] for e in live.events if e.type == "summary"]
    assert summaries == [["Начали с бага оплаты"], ["Итог"]]
    assert llm.calls == 0


def test_the_demo_still_works_with_no_budget(isolated_env):
    settings = demo_settings(
        isolated_env,
        llm_daily_budget_usd=0.0,
        llm_price_input_per_mtok=1.0,
        llm_price_output_per_mtok=1.0,
    )
    mid = seed(settings)
    llm = PricedLLM()
    app = create_app(settings, embedder=FakeEmbedder(), llm=llm, replay_sleep=lambda s: None)
    client = visitor(app)

    assert client.get("/api/config").json()["demo"]["budget_exhausted"] is True
    assert not ask_events(client, EXAMPLE)["answer"]["refused"]  # the cache still answers
    events = ask_events(client, "Кто берёт регресс?")  # anything else: search only
    assert events["answer"]["reason"] == "budget_exhausted" and events["sources"]["sources"]
    session = client.post("/api/live/replay", headers=WEB, json={"meeting_id": mid}).json()
    live = app.state.hub.get(session["session"]["id"])
    wait_ended(live)
    assert [e.data["points"] for e in live.events if e.type == "summary"][-1] == ["Итог"]
    assert llm.calls == 0


# --------------------------------------------------------------------------- limits


def test_question_quota_per_visitor_and_per_ip(demo):
    app, llm, _ = demo
    question = "Кто отвечает за регресс?"
    alice = visitor(app)
    answers = [ask_events(alice, question)["answer"] for _ in range(3)]
    assert [a.get("reason") for a in answers][-1] == "visitor_limit"
    assert llm.calls == 2
    assert alice.get("/api/config").json()["demo"]["questions_left"] == 0
    # A new cookie from the same address gets its own quota, up to 3x per IP in total.
    for _ in range(2):
        other = visitor(app)
        assert all(not ask_events(other, question)["answer"].get("reason") for _ in range(2))
    last = visitor(app)
    assert ask_events(last, question)["answer"]["reason"] == "visitor_limit"
    assert llm.calls == 6


def test_questions_that_cost_nothing_do_not_use_the_quota(isolated_env):
    """C7: refused before the model is called (no budget left), or the call failed."""
    priced = {"llm_price_input_per_mtok": 1.0, "llm_price_output_per_mtok": 1.0}
    settings = demo_settings(isolated_env, llm_daily_budget_usd=0.0, **priced)
    seed(settings)
    app = create_app(settings, embedder=FakeEmbedder(), llm=PricedLLM())
    client = visitor(app)
    for _ in range(3):
        assert ask_events(client, "Кто берёт регресс?")["answer"]["reason"] == "budget_exhausted"
    assert client.get("/api/config").json()["demo"]["questions_left"] == 2

    failing = FailingLLM()
    app = create_app(demo_settings(isolated_env), embedder=FakeEmbedder(), llm=failing)
    client = visitor(app)
    for _ in range(3):
        message = ask_events(client, "Кто берёт регресс?")["error"]["message"]
        assert message.startswith("Не удалось получить ответ модели (") and "overloaded" in message
    assert failing.calls == 3
    assert client.get("/api/config").json()["demo"]["questions_left"] == 2


def test_a_question_to_an_index_of_another_search_model_says_what_to_do(isolated_env):
    """MC_EMBEDDING_MODEL was changed: search said so, a question got «Внутренняя ошибка»."""

    class NoModel(FakeEmbedder):
        def load(self) -> None:
            raise EmbeddingModelError("offline", repo="intfloat/multilingual-e5-small")

    settings = demo_settings(isolated_env)
    seed(settings)
    llm = CountingLLM()
    for embedder, said in (
        (FakeEmbedder(128), "переиндексируйте её командой mc reindex --all"),
        (NoModel(), "Не удалось скачать модель поиска"),
    ):
        client = visitor(create_app(settings, embedder=embedder, llm=llm))
        assert said in ask_events(client, "Кто берёт регресс?")["error"]["message"]
        assert client.get("/api/config").json()["demo"]["questions_left"] == 2
    assert llm.calls == 0


def test_rate_limit_per_ip(isolated_env):
    settings = demo_settings(isolated_env, demo_requests_per_minute=3)
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM())
    client = visitor(app)
    codes = [client.post("/api/live/0/stop", headers=WEB).status_code for _ in range(4)]
    assert codes == [404, 404, 404, 429]
    assert client.get("/api/config").status_code == 200  # reading is not limited


def test_rate_limit_counts_an_ipv6_64_as_one_client(isolated_env):
    """AUDIT S2: a fresh address from the same /64 does not get a fresh allowance."""
    settings = demo_settings(isolated_env, demo_requests_per_minute=2)
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM())

    def stop_from(host: str) -> int:
        client = TestClient(app, base_url="https://demo.test", client=(host, 50000))
        return client.post("/api/live/0/stop", headers=WEB).status_code

    assert [stop_from("2001:db8:1:2::1"), stop_from("2001:db8:1:2::ffff")] == [404, 404]
    assert stop_from("2001:db8:1:2::abcd") == 429  # the same /64: the limit is used up
    assert stop_from("2001:db8:1:3::1") == 404  # another /64 is another client


def test_usage_ledger_is_not_public_in_the_demo(demo):
    """AUDIT S3: the demo does not show what the model costs or how many tokens it used
    (``mc usage`` and local mode still do: tests/test_rag_api_eval.py)."""
    app, _, _ = demo
    client = visitor(app)
    assert client.get("/api/usage").status_code == 404
    assert client.get("/api/usage?days=30").status_code == 404


def test_open_streams_are_capped(demo):
    app, _, _ = demo
    client = visitor(app)
    streams = app.state.streams
    taken = [streams.acquire("testclient") for _ in range(4)]  # the per-IP maximum
    assert all(taken)
    r = client.post("/api/ask", headers=WEB, json={"question": "Кто берёт регресс?"})
    assert r.status_code == 429
    for _ in taken:
        streams.release("testclient")
    assert ask_events(client, "Кто берёт регресс?")["answer"]
    assert streams.open_streams() == 0  # the finished answer gave its slot back


def test_sandbox_limits_on_documents(isolated_env):
    settings = demo_settings(isolated_env, demo_max_documents=2, demo_max_chunks=3)
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM())
    client = visitor(app)
    big = "\n\n".join(f"Абзац номер {i}. " + "слово " * 160 for i in range(10))
    r = upload(client, "big.txt", big)
    assert r.status_code == 413 and "фрагментов" in r.json()["detail"]
    assert upload(client, "a.txt", "Первый документ.").status_code == 200
    assert upload(client, "b.txt", "Второй документ.").status_code == 200
    assert upload(client, "c.txt", "Третий документ.").status_code == 429


def test_parallel_uploads_cannot_pass_the_document_limit(isolated_env, monkeypatch):
    """Four uploads at once into a sandbox with room for two. All four pass the early
    check together; the check under the indexing lock lets exactly two in."""
    from meeting_copilot.api import context, documents

    monkeypatch.setattr(context, "UPLOAD_SLOTS", 4)  # all four in progress at once
    settings = demo_settings(isolated_env, demo_max_documents=2)
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM())
    client = visitor(app)
    client.get("/api/config")  # one visitor: the cookie is set before the uploads start
    together = threading.Barrier(4, timeout=10)
    save = documents.save_limited

    def save_then_wait(*args):
        save(*args)
        together.wait()  # nobody reaches the lock before all four passed the early check

    monkeypatch.setattr(documents, "save_limited", save_then_wait)
    codes: list[int] = []

    def send(i: int) -> None:
        codes.append(upload(client, f"{i}.txt", f"Документ номер {i}.").status_code)

    threads = [threading.Thread(target=send, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert sorted(codes) == [200, 200, 429, 429]
    docs = client.get("/api/documents").json()["documents"]
    assert len([d for d in docs if not d["shared"]]) == 2


def test_parallel_audio_uploads_cannot_pass_the_meeting_limit(isolated_env, stereo_wav):
    from meeting_copilot.api.context import MEETINGS_FULL
    from meeting_copilot.stt.fake import FakeSTT

    settings = demo_settings(isolated_env, demo_max_documents=1, demo_audio_upload=True)
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM(), stt=FakeSTT(["реплика"]))
    client = visitor(app)
    gate = threading.Event()
    # The queue is busy, so both uploads pass the check made when they are sent.
    app.state.jobs.submit("hold", "hold", lambda job: {"held": gate.wait(10)})
    ids = []
    for _ in range(2):
        with stereo_wav.open("rb") as fh:
            r = client.post(
                "/api/meetings/upload", headers=WEB, files={"file": ("call.wav", fh, "audio/wav")}
            )
        assert r.status_code == 200, r.text
        ids.append(r.json()["job"]["id"])
    gate.set()
    app.state.jobs.wait_idle()
    done, refused = (client.get(f"/api/jobs/{i}").json()["job"] for i in ids)
    assert done["state"] == "done", done
    assert (refused["state"], refused["message"]) == ("error", MEETINGS_FULL)
    meetings = client.get("/api/meetings").json()["meetings"]
    assert len([m for m in meetings if not m["shared"]]) == 1


def test_a_visitors_meeting_is_summarized_once(isolated_env, stereo_wav):
    """S1: asking again returns the stored summary; the model is not paid twice."""
    from meeting_copilot.stt.fake import FakeSTT

    settings = demo_settings(isolated_env, demo_audio_upload=True)
    llm = CountingLLM()
    app = create_app(settings, embedder=FakeEmbedder(), llm=llm, stt=FakeSTT(["реплика"]))
    client = visitor(app)
    with stereo_wav.open("rb") as fh:
        r = client.post(
            "/api/meetings/upload", headers=WEB, files={"file": ("call.wav", fh, "audio/wav")}
        )
    app.state.jobs.wait_idle()
    job = client.get(f"/api/jobs/{r.json()['job']['id']}").json()["job"]
    mid = job["result"]["meeting_id"]
    first, again = (
        client.post(f"/api/meetings/{mid}/summary", headers=WEB).json() for _ in range(2)
    )
    assert first == again and llm.calls == 1


def test_audio_upload_is_off_in_the_demo(demo):
    app, _, _ = demo
    client = visitor(app)
    r = client.post("/api/meetings/upload", headers=WEB, files={"file": ("a.wav", b"RIFF")})
    assert r.status_code == 403
    assert client.get("/api/config").json()["demo"]["audio_upload"] is False


def test_sweeper_deletes_old_sandboxes_only(demo, isolated_env):
    app, _, _ = demo
    upload(visitor(app), "safe.txt", SAFE)
    db = isolated_env / "data" / "meeting_copilot.sqlite3"
    conn = connect(db)
    shared_before = conn.execute(
        "SELECT COUNT(*) FROM documents WHERE workspace = 'shared'"
    ).fetchone()[0]
    assert sweep_expired(conn, ttl_hours=24) == (0, 0)  # too young
    with conn:
        conn.execute(
            "UPDATE documents SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-25 hours')"
        )  # everything is old now, the archive included
    assert sweep_expired(conn, ttl_hours=24) == (0, 1)
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == shared_before
    assert (
        conn.execute("SELECT COUNT(*) FROM chunks WHERE workspace != 'shared'").fetchone()[0] == 0
    )


# ------------------------------------------- audit F01: an id that changes hands mid-request


class HandsOverAfterCheck:
    """A request's connection: right after its ownership check (``owned_row``) another
    connection runs ``hook``, e.g. gives the checked id to another sandbox, as a deleted and
    reused id would."""

    def __init__(self, conn, table: str, hook):
        self._conn, self._table, self._hook = conn, table, hook

    def execute(self, sql, params=()):
        cursor = self._conn.execute(sql, params)
        if self._hook and sql.startswith(f"SELECT * FROM {self._table} WHERE id = ?"):  # noqa: S608
            hook, self._hook = self._hook, None
            hook()
        return cursor

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __enter__(self):
        return self._conn.__enter__()

    def __exit__(self, *exc):
        return self._conn.__exit__(*exc)


def _race(monkeypatch, table: str, hook) -> None:
    from meeting_copilot.api import context as api_module

    real = api_module.connect
    pending = [hook]

    def connect_racing(*args, **kwargs):
        conn = real(*args, **kwargs)
        return HandsOverAfterCheck(conn, table, pending.pop()) if pending else conn

    monkeypatch.setattr(api_module, "connect", connect_racing)


BOB = "b" * 32


def test_reading_a_document_never_shows_a_reused_ids_new_owner(demo, monkeypatch, isolated_env):
    app, _, _ = demo
    alice = visitor(app)
    doc_id = upload(alice, "mine.txt", "Мой документ про релиз.").json()["document"]["document_id"]
    db_path = demo_settings(isolated_env).db_path

    def reuse_the_id_for_bob():
        with closing(connect(db_path)) as other, other:
            other.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            other.execute(
                "INSERT INTO documents (id, workspace, name, kind, sha256, size_bytes)"
                " VALUES (?, ?, 'bob.txt', 'txt', 'h', 1)",
                (doc_id, BOB),
            )
            other.execute(
                "INSERT INTO chunks (document_id, workspace, ordinal, text, search_text)"
                " VALUES (?, ?, 0, ?, ?)",
                (doc_id, BOB, SAFE, SAFE),
            )

    _race(monkeypatch, "documents", reuse_the_id_for_bob)
    r = alice.get(f"/api/documents/{doc_id}")
    assert SAFE not in r.text


@pytest.mark.parametrize("table", ["documents", "meetings"])
def test_deleting_never_removes_a_reused_ids_new_owner(demo, monkeypatch, isolated_env, table):
    app, _, _ = demo
    alice = visitor(app)
    db_path = demo_settings(isolated_env).db_path
    doc_id = upload(alice, "mine.txt", "Мой документ.").json()["document"]["document_id"]
    with closing(connect(db_path)) as conn, conn:
        mine = conn.execute("SELECT workspace FROM documents WHERE id = ?", (doc_id,)).fetchone()[0]
        meeting_id = conn.execute(
            "INSERT INTO meetings (title, source, started_at, stt_engine, language, workspace)"
            " VALUES ('Моя встреча', 'file', '2026-01-01', 'fake', 'ru', ?)",
            (mine,),
        ).lastrowid
    row_id = doc_id if table == "documents" else meeting_id

    def give_to_bob():
        with closing(connect(db_path)) as other, other:
            other.execute(f"UPDATE {table} SET workspace = ? WHERE id = ?", (BOB, row_id))  # noqa: S608

    _race(monkeypatch, table, give_to_bob)
    assert alice.delete(f"/api/{table}/{row_id}", headers=WEB).status_code == 404
    with closing(connect(db_path)) as conn:
        owner = conn.execute(f"SELECT workspace FROM {table} WHERE id = ?", (row_id,)).fetchone()  # noqa: S608
    assert owner[0] == BOB  # Bob's object is still there


# ---------------------------------------------------------- security audit F07, F08


def test_daily_uploads_are_limited_per_address(isolated_env):
    """F07: each made-up visitor id is a fresh sandbox, so the daily cap is per address."""
    settings = demo_settings(isolated_env, demo_uploads_per_day=2)
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM())
    replies = [upload(visitor(app), f"{i}.txt", f"Документ номер {i}.") for i in range(3)]
    assert [r.status_code for r in replies] == [200, 200, 429]
    assert "загрузок" in replies[2].json()["detail"]


def test_turned_down_uploads_do_not_use_the_daily_quota(isolated_env):
    """C7: a file that is too large or unreadable is not one of the day's uploads."""
    settings = demo_settings(isolated_env, demo_uploads_per_day=1, max_document_mb=1)
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM())
    client = visitor(app)
    assert upload(client, "big.txt", "слово " * 2**18).status_code == 413
    assert upload(client, "empty.txt", "").status_code == 422
    assert upload(client, "ok.txt", "Документ.").status_code == 200
    assert upload(client, "more.txt", "Ещё документ.").status_code == 429


def test_visitors_together_cannot_fill_the_database(isolated_env):
    """F07: a ceiling on the chunks of all sandboxes together; the archive does not count."""
    settings = demo_settings(isolated_env, demo_max_total_chunks=2)
    seed(settings)  # the archive alone holds more chunks than the ceiling
    app = create_app(settings, embedder=FakeEmbedder(), llm=CountingLLM())
    alice, bob, carol = visitor(app), visitor(app), visitor(app)
    big = "\n\n".join(f"Абзац номер {i}. " + "слово " * 160 for i in range(10))
    assert upload(alice, "a.txt", "Документ Алисы.").status_code == 200
    r = upload(bob, "big.txt", big)  # fits Bob's sandbox, not what is left of the demo
    assert r.status_code == 503 and "заполнено" in r.json()["detail"]
    assert upload(bob, "b.txt", "Документ Боба.").status_code == 200
    r = upload(carol, "c.txt", "Документ Кэрол.")
    assert r.status_code == 503 and "заполнено" in r.json()["detail"]


def test_uploads_wait_briefly_for_a_slot_then_get_503(isolated_env, monkeypatch):
    """F08: only a few uploads at once; the next one is refused before it is written to disk."""
    from meeting_copilot.api import context, documents

    monkeypatch.setattr(context, "UPLOAD_WAIT_S", 0.1)
    app = create_app(demo_settings(isolated_env), embedder=FakeEmbedder(), llm=CountingLLM())
    client = visitor(app)
    saved = []
    save = documents.save_limited
    monkeypatch.setattr(documents, "save_limited", lambda *args: saved.append(args) or save(*args))
    slots = app.state.upload_slots
    taken = [slots.acquire(timeout=0) for _ in range(context.UPLOAD_SLOTS)]
    assert all(taken)
    r = upload(client, "a.txt", "Документ.")
    assert r.status_code == 503 and r.headers["retry-after"]
    assert saved == []
    for _ in taken:
        slots.release()
    assert upload(client, "a.txt", "Документ.").status_code == 200
    assert len(saved) == 1


def test_documents_are_parsed_before_waiting_for_the_indexing_lock(isolated_env, monkeypatch):
    """F08: parsing and chunking need no lock, and the request's copy of the file is freed
    before the parsing starts. Only storing the document waits for the lock."""
    from meeting_copilot.api import documents

    app = create_app(demo_settings(isolated_env), embedder=FakeEmbedder(), llm=CountingLLM())
    client = visitor(app)
    client.get("/api/config")
    received, closed_when_parsed = [], []
    parsed = threading.Event()
    save, prepare = documents.save_limited, documents.prepare_document

    def save_spy(upload_file, *args):
        received.append(upload_file)
        return save(upload_file, *args)

    def prepare_spy(*args, **kwargs):
        closed_when_parsed.append(all(f.file.closed for f in received))
        parsed.set()
        return prepare(*args, **kwargs)

    monkeypatch.setattr(documents, "save_limited", save_spy)
    monkeypatch.setattr(documents, "prepare_document", prepare_spy)
    replies = []
    with app.state.ingest_lock:  # somebody else's document is being stored
        sender = threading.Thread(
            target=lambda: replies.append(upload(client, "a.txt", "Документ про релиз."))
        )
        sender.start()
        assert parsed.wait(10)  # parsed while the lock is still taken
    sender.join(timeout=30)
    assert closed_when_parsed == [True]
    assert replies[0].status_code == 200, replies[0].text


def test_health_check_answers_while_uploads_hold_every_worker_thread(demo):
    """F08: blocked uploads take the thread pool; the health check must not need it, or
    Docker would see a stuck server where there is only a busy one."""
    import anyio
    import httpx

    app, _, _ = demo
    release = threading.Event()

    async def main() -> int:
        limiter = anyio.to_thread.current_default_thread_limiter()
        limiter.total_tokens = 1
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(anyio.to_thread.run_sync, release.wait, 10)  # the only worker
                await anyio.sleep(0.05)
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="https://d.test") as c:
                    with anyio.fail_after(2):
                        status = (await c.get("/healthz")).status_code
                release.set()
                return status
        finally:
            release.set()

    assert anyio.run(main) == 200


def test_an_aes_encrypted_pdf_upload_is_refused_as_unreadable(demo, aes256_pdf):
    """F11: a bad file, not a server error."""
    app, _, _ = demo
    r = visitor(app).post("/api/documents", headers=WEB, files={"file": ("aes.pdf", aes256_pdf)})
    assert r.status_code == 422
    assert r.json()["detail"] == "aes.pdf: файл повреждён, прочитать его не удалось"
