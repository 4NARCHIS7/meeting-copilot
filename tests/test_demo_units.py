"""Stage 5 building blocks: cookies, limits, quotas, cache, seeding, workspace search."""

import gc
import threading
from pathlib import Path

import pytest

from meeting_copilot.api.context import client_ip_key
from meeting_copilot.config import load_settings
from meeting_copilot.db import connect, open_db
from meeting_copilot.demo import cache
from meeting_copilot.demo.limits import RateLimiter, StreamLimiter, questions_left, take_quota
from meeting_copilot.demo.sandbox import new_visitor_id, sign_visitor, verify_visitor
from meeting_copilot.demo.seed import (
    REPLAY_CHECKPOINT_WORDS,
    import_corpus,
    load_examples,
    plan_seed,
    replay_checkpoints,
    run_seed,
)
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.search import search
from meeting_copilot.kb.store import ingest_document
from meeting_copilot.live import ROLLING_MIN_WORDS, LiveHub
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import MeetingSummary
from meeting_copilot.transcripts import load_segments, parse_transcript
from meeting_copilot.workspace import LOCAL, SHARED, sandbox_scope

CORPUS = Path(__file__).parents[1] / "bench" / "kb"
SECRET = "s" * 40
SUMMARY = "САММАРИ:\n- Обсудили релиз.\nРЕШЕНИЯ:\n- нет\nЗАДАЧИ:\n- нет\n"


# ------------------------------------------------------------------------ cookies


def test_visitor_cookie_round_trip():
    vid = new_visitor_id()
    assert len(vid) == 32 and verify_visitor(SECRET, sign_visitor(SECRET, vid)) == vid
    assert verify_visitor(SECRET, sign_visitor("t" * 40, vid)) is None
    assert verify_visitor(SECRET, None) is None
    assert verify_visitor(SECRET, "shared." + sign_visitor(SECRET, "shared").split(".")[1]) is None


def test_scopes():
    vid = new_visitor_id()
    scope = sandbox_scope(vid)
    assert scope.sees(SHARED) and scope.sees(vid) and not scope.sees(new_visitor_id())
    assert scope.can_change(vid) and not scope.can_change(SHARED)
    assert LOCAL.sees("anything") and LOCAL.can_change(SHARED)
    assert LOCAL.where("w") == ("1", [])
    with pytest.raises(ValueError, match="invalid visitor id"):
        sandbox_scope(SHARED)


# ------------------------------------------------------------------------- limits


def test_ipv6_clients_are_counted_per_64_prefix():
    """AUDIT S2: an IPv6 client usually holds a whole /64 and could pick a fresh address
    for every request; the per-address limits count the /64 as one client."""
    assert client_ip_key("2001:db8:1:2::1") == client_ip_key("2001:db8:1:2::ffff")
    assert client_ip_key("2001:db8:1:2:aaaa:bbbb:cccc:dddd") == "2001:db8:1:2::/64"
    assert client_ip_key("2001:db8:1:3::1") != client_ip_key("2001:db8:1:2::1")


def test_ipv4_keys_and_names_that_are_not_addresses():
    assert client_ip_key("198.51.100.7") == "198.51.100.7"
    assert client_ip_key("198.51.100.8") != client_ip_key("198.51.100.7")
    assert client_ip_key("::ffff:198.51.100.7") == "198.51.100.7"  # IPv4 over an IPv6 socket
    assert client_ip_key("unknown") == "unknown"
    assert client_ip_key("testclient") == "testclient"
    assert client_ip_key("") == ""


def test_rate_limiter_sliding_window():
    now = [0.0]
    limiter = RateLimiter(2, window_s=60, clock=lambda: now[0])
    assert limiter.allow("a") and limiter.allow("a") and not limiter.allow("a")
    assert limiter.allow("b")  # per key
    now[0] = 60.5
    assert limiter.allow("a")


def test_stream_slots_are_released_on_end_failure_and_abandonment():
    limiter = StreamLimiter(total=10, per_key=2)

    def body():
        yield "a"
        yield "b"

    assert limiter.acquire("ip")
    assert list(limiter.guard("ip", body())) == ["a", "b"]  # ran to the end
    assert limiter.open_streams() == 0

    def broken():
        yield "a"
        raise RuntimeError("boom")

    assert limiter.acquire("ip")
    with pytest.raises(RuntimeError):
        list(limiter.guard("ip", broken()))
    assert limiter.open_streams() == 0

    assert limiter.acquire("ip")
    guarded = limiter.guard("ip", body())  # the client left before the first byte
    del guarded
    gc.collect()
    assert limiter.open_streams() == 0


def test_stream_limits_total_and_per_key():
    limiter = StreamLimiter(total=3, per_key=2)
    assert limiter.acquire("a") and limiter.acquire("a") and not limiter.acquire("a")
    assert limiter.acquire("b") and not limiter.acquire("c")  # total reached
    limiter.release("a")
    assert limiter.acquire("c")


def test_question_quota_is_all_or_nothing_and_atomic(tmp_path):
    path = tmp_path / "q.sqlite3"
    open_db(path).close()
    barrier = threading.Barrier(10)
    granted = []

    def worker():
        conn = connect(path, check_same_thread=False)
        barrier.wait()
        if take_quota(conn, [("v:x", 3), ("ip:1", 100)]):
            granted.append(1)
        conn.close()

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(granted) == 3
    conn = connect(path)
    assert questions_left(conn, "v:x", 3) == 0
    # A refused question counts nowhere, not even on the quota that still had room.
    assert not take_quota(conn, [("ip:1", 100), ("v:x", 3)])
    assert questions_left(conn, "ip:1", 100) == 97


# -------------------------------------------------------------------------- cache


def test_question_key_ignores_case_yo_spacing_and_question_mark():
    assert cache.question_key("  Где  ЁЛКА?? ") == cache.question_key("где елка")


def test_cached_summarizer_publishes_checkpoints_in_order():
    hub = LiveHub()
    session = hub.create("t", "replay")
    segments = parse_transcript(
        "\n".join(f"[00:0{i}] Я: реплика {i}" for i in range(1, 6)), default_title="t"
    ).segments
    summarizer = cache.CachedSummarizer(
        session, {2: MeetingSummary(points=["два"]), 4: MeetingSummary(points=["четыре"])}
    )
    published = []
    for seg in segments:
        session.add_segment(seg)
        summarizer.maybe_run()
        published = [e.data["points"] for e in session.events if e.type == "summary"]
    assert published == [["два"], ["четыре"]]
    summarizer.finish()
    assert [e.data["points"] for e in session.events if e.type == "summary"] == published


def test_cached_summarizer_without_checkpoints_says_so_once():
    session = LiveHub().create("t", "replay")
    summarizer = cache.CachedSummarizer(session, {})
    assert session.events == []  # nothing before the replay's own "live" status
    summarizer.maybe_run()
    summarizer.maybe_run()
    summarizer.finish()
    assert [e.type for e in session.events] == ["notice"]


# --------------------------------------------------------------------------- seed


def test_replay_checkpoints_follow_their_own_word_step():
    text = "\n".join(f"[00:{i:02d}] Я: " + "слово " * 50 for i in range(1, 8))
    segments = parse_transcript(text, default_title="t").segments
    # 50 words per utterance: refresh after 120+ new words (3 utterances) and at the end.
    assert REPLAY_CHECKPOINT_WORDS == 120
    assert replay_checkpoints(segments) == [3, 6, 7]


def test_every_demo_meeting_shows_a_summary_before_its_end(tmp_path):
    """A live call refreshes its summary every ROLLING_MIN_WORDS (250) words, more than a
    whole demo meeting has: the demo keeps its own step, so a replay still shows one (all
    but the shortest meeting, which reaches it only with its last line)."""
    conn = open_db(tmp_path / "demo.sqlite3")
    import_corpus(conn, FakeEmbedder(), CORPUS, max_bytes=2**20)
    meetings = [load_segments(conn, r[0]) for r in conn.execute("SELECT id FROM meetings")]
    assert len(meetings) == 7
    assert all(sum(len(s.text.split()) for s in m) < ROLLING_MIN_WORDS for m in meetings)
    assert sum(len(replay_checkpoints(m)) >= 2 for m in meetings) == 6


def test_seed_fills_the_cache_once(tmp_path):
    conn = open_db(tmp_path / "demo.sqlite3")
    embedder = FakeEmbedder()
    settings = load_settings(llm_provider="fake", rag_min_cosine=0.0)
    questions = load_examples(CORPUS)
    assert len(questions) == 4

    assert import_corpus(conn, embedder, CORPUS, max_bytes=2**20) == (7, 8)
    assert import_corpus(conn, embedder, CORPUS, max_bytes=2**20) == (0, 0)  # idempotent

    plan = plan_seed(conn, questions)
    llm = FakeLLM(script=[SUMMARY] * (len(plan.summaries) + sum(map(len, plan.replays.values()))))
    report = run_seed(conn, embedder, llm, settings, plan, questions)
    assert report.errors == []
    assert report.summaries == 7 and report.answers == 4 and report.replay_summaries >= 7
    assert cache.example_questions(conn) == questions  # in the file's order
    assert plan_seed(conn, questions).calls == 0  # nothing left to compute: no second bill
    # The refusal example is cached as a refusal, the others as answers with citations.
    refused = [cache.cached_answer(conn, q)[1].data["refused"] for q in questions]
    assert refused[-1] is True

    # An example removed from the file disappears from the buttons on the next run.
    run_seed(conn, embedder, FakeLLM(), settings, plan_seed(conn, questions[:2]), questions[:2])
    assert cache.example_questions(conn) == questions[:2]


def test_seed_worst_case_bound_is_reported(tmp_path):
    from meeting_copilot.rag.usage import Price

    conn = open_db(tmp_path / "demo.sqlite3")
    import_corpus(conn, FakeEmbedder(), CORPUS, max_bytes=2**20)
    plan = plan_seed(conn, ["вопрос"])
    assert plan.calls > 7
    assert plan.worst_case_usd(Price(0.30, 2.50, 0.30, 0.03), "m") < 1.0
    assert plan.worst_case_usd(None, "m") is None


# ------------------------------------------------------------------------- search


def test_search_never_returns_other_workspaces(tmp_path):
    conn = open_db(":memory:")
    embedder = FakeEmbedder()
    alice, bob = new_visitor_id(), new_visitor_id()
    for name, text, ws in (
        ("a.txt", "Секретный порт шлюза 9443 у Алисы.", alice),
        ("b.txt", "Секретный порт шлюза 7443 у Боба.", bob),
        ("s.txt", "Общий порт шлюза 8443 для всех.", SHARED),
    ):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        ingest_document(conn, embedder, path, max_bytes=2**20, workspace=ws)
    for mode in ("hybrid", "fts", "vector"):
        texts = " ".join(
            h.text
            for h in search(
                conn,
                embedder,
                "секретный порт шлюза 7443",
                k=10,
                mode=mode,
                workspaces=(SHARED, alice),
            )
        )
        assert "7443" not in texts and "8443" in texts, mode
    everything = search(conn, embedder, "порт шлюза", k=10)
    assert len(everything) == 3  # no filter in local mode / the CLI


# ------------------------------------------------- audit F01: an id that changes hands


ALICE, BOB = "a" * 32, "b" * 32


def _alices_meeting(tmp_path):
    from meeting_copilot.kb.store import import_transcript

    db_path = tmp_path / "kb.sqlite3"
    conn = open_db(db_path)
    mid, _ = import_transcript(
        conn,
        FakeEmbedder(),
        CORPUS / "meetings" / "2026-11-10_mobile_planning.md",
        max_bytes=2**20,
        workspace=ALICE,
    )
    return db_path, conn, mid


def _give_to_bob(db_path, mid) -> None:
    """Another connection moves the meeting to Bob's sandbox: what a reused id looks like."""
    from contextlib import closing

    with closing(connect(db_path)) as other, other:
        other.execute("UPDATE meetings SET workspace = ? WHERE id = ?", (BOB, mid))


def test_summary_is_not_written_to_a_meeting_that_changed_hands(tmp_path):
    from meeting_copilot.rag.summary import summarize_meeting

    db_path, conn, mid = _alices_meeting(tmp_path)
    settings = load_settings(llm_provider="fake")
    with pytest.raises(KeyError):
        summarize_meeting(conn, FakeLLM(script=[SUMMARY]), mid, settings, workspace=BOB)

    class HandsOverWhileWriting(FakeLLM):
        def stream(self, request):
            _give_to_bob(db_path, mid)
            yield from super().stream(request)

    with pytest.raises(KeyError):
        summarize_meeting(
            conn, HandsOverWhileWriting(script=[SUMMARY]), mid, settings, workspace=ALICE
        )
    assert conn.execute("SELECT COUNT(*) FROM meeting_summaries").fetchone()[0] == 0


def test_reindex_never_writes_chunks_into_a_meeting_that_changed_hands(tmp_path):
    from meeting_copilot.kb.store import KnowledgeBaseError, reindex_meeting

    db_path, conn, mid = _alices_meeting(tmp_path)
    with pytest.raises(KnowledgeBaseError, match="does not exist"):
        reindex_meeting(conn, FakeEmbedder(), mid, workspace=BOB)

    class HandsOverWhileEmbedding(FakeEmbedder):
        def embed_passages(self, texts):
            _give_to_bob(db_path, mid)
            return super().embed_passages(texts)

    with pytest.raises(KnowledgeBaseError, match="does not exist"):
        reindex_meeting(conn, HandsOverWhileEmbedding(), mid, workspace=ALICE)
    # Alice's text never landed in Bob's sandbox.
    assert (
        conn.execute("SELECT COUNT(*) FROM chunks WHERE workspace = ?", (BOB,)).fetchone()[0] == 0
    )


def test_replay_checks_the_workspace_of_the_meeting(tmp_path):
    from meeting_copilot.live import start_replay

    db_path, _conn, mid = _alices_meeting(tmp_path)
    with pytest.raises(KeyError):
        start_replay(LiveHub(), db_path, mid, speed=60, summarizer_factory=None, workspace=BOB)
    session = start_replay(
        LiveHub(),
        db_path,
        mid,
        speed=60,
        summarizer_factory=None,
        workspace=ALICE,
        sleep=lambda s: None,
    )
    assert session.title
