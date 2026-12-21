import threading
from pathlib import Path

import pytest

from meeting_copilot.audio import Channel
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.store import import_transcript
from meeting_copilot.live import LiveHub, RollingSummarizer, start_replay
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.transcripts import StoredSegment

CORPUS = Path(__file__).parents[1] / "bench" / "kb"
SUMMARY = (
    "САММАРИ:\n- Релиз перенесли.\nРЕШЕНИЯ:\n"
    "- [01:10] Релиз 14 декабря | «релиз мобильного приложения переносим"
    " с первого декабря на 14 декабря»\n"
    "ЗАДАЧИ:\n- нет\n"
)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "live.sqlite3"
    conn = open_db(path)
    mid, _ = import_transcript(
        conn, FakeEmbedder(), CORPUS / "meetings" / "2026-11-10_mobile_planning.md", max_bytes=2**20
    )
    conn.close()
    return path, mid


def wait_ended(session, timeout=10):
    session.events_after(len(session.events), timeout=0)
    deadline = threading.Event()
    for _ in range(int(timeout * 100)):
        if session.state == "ended":
            return
        deadline.wait(0.01)
    raise AssertionError("session did not end")


def test_replay_emits_every_segment_then_ends(db):
    path, mid = db
    hub = LiveHub()
    session = start_replay(hub, path, mid, speed=60, summarizer_factory=None, sleep=lambda s: None)
    wait_ended(session)
    types = [e.type for e in session.events]
    assert types[0] == "status" and types[-1] == "status"
    segments = [e.data for e in session.events if e.type == "segment"]
    assert len(segments) == 13
    assert [s["id"] for s in segments] == list(range(1, 14))
    assert segments[1]["label"] == "Собеседник" and segments[1]["speaker"] == "Олег"
    assert [e.id for e in session.events] == list(range(1, len(session.events) + 1))


def test_replay_waits_scaled_and_capped(db):
    path, mid = db
    waits: list[float] = []
    session = start_replay(
        LiveHub(), path, mid, speed=10, summarizer_factory=None, sleep=waits.append
    )
    wait_ended(session)
    assert max(waits) <= 3.0  # long silences are shortened
    assert waits[1] == pytest.approx((12 - 4) / 10)  # 00:04 -> 00:12 at 10x


def test_events_after_resumes_and_waits():
    session = LiveHub().create("t", "replay")
    session.publish("status", {"state": "live"})
    session.publish("notice", {"message": "x"})
    assert [e.id for e in session.events_after(1, timeout=0)] == [2]
    got = []
    t = threading.Thread(target=lambda: got.extend(session.events_after(2, timeout=5)))
    t.start()
    session.publish("notice", {"message": "y"})
    t.join(2)
    assert [e.id for e in got] == [3]


def test_rolling_summary_is_published(db):
    path, mid = db
    llm = FakeLLM(script=[SUMMARY, SUMMARY])
    settings = load_settings(llm_provider="fake")
    session = start_replay(
        LiveHub(),
        path,
        mid,
        speed=60,
        sleep=lambda s: None,
        summarizer_factory=lambda s: RollingSummarizer(s, path, lambda: llm, settings),
    )
    wait_ended(session)
    summaries = [e.data for e in session.events if e.type == "summary"]
    assert summaries, "the final forced refresh must publish a summary"
    assert summaries[-1]["decisions"][0]["timestamp"] == "01:10"
    # The summary is published before the session ends.
    assert session.events[-1].type == "status"


def test_summary_failure_becomes_a_notice_not_a_crash(db):
    from meeting_copilot.rag.llm import LLMError

    class Broken(FakeLLM):
        def stream(self, request):
            raise LLMError("gemini HTTP 503: high demand")

    path, mid = db
    session = start_replay(
        LiveHub(),
        path,
        mid,
        speed=60,
        sleep=lambda s: None,
        summarizer_factory=lambda s: RollingSummarizer(
            s, path, Broken, load_settings(llm_provider="fake")
        ),
    )
    wait_ended(session)
    notices = [e.data["message"] for e in session.events if e.type == "notice"]
    expected = (
        "Саммари не обновилось: Не удалось получить ответ модели (gemini HTTP 503: high demand)"
    )
    assert expected in notices
    assert len([e for e in session.events if e.type == "segment"]) == 13


def test_a_replay_that_crashes_still_ends_and_frees_its_slot(db):
    """A summarizer bug must not leave the session "live" forever: its stream would never
    close and, in the demo, the visitor's address would stay out of slots."""

    class Crashing:
        def maybe_run(self, *, force=False):
            return None

        def finish(self, *, final=True, timeout=120.0):
            raise RuntimeError("boom")

    path, mid = db
    hub = LiveHub(per_address=1)
    session = start_replay(
        hub,
        path,
        mid,
        speed=60,
        sleep=lambda s: None,
        summarizer_factory=lambda s: Crashing(),
        address="192.0.2.1",
    )
    wait_ended(session)
    assert not session.running
    hub.create("again", "replay", address="192.0.2.1")  # the slot is free again


def test_context_window_is_recent_and_bounded():
    from meeting_copilot.audio import Channel
    from meeting_copilot.transcripts import StoredSegment

    session = LiveHub().create("t", "agent")
    for i in range(40):
        t = i * 20.0
        session.add_segment(StoredSegment(Channel.ME, t, t + 19, f"реплика {i} " * 8, "x"))
    window = session.context_window()
    assert window[-1].t_start == 780.0
    assert window[0].t_end >= 799 - 180
    assert sum(len(s.text) for s in window) <= 1500


def test_hub_evicts_ended_sessions_only():
    from meeting_copilot import live

    hub = LiveHub()
    sessions = [hub.create(str(i), "replay") for i in range(live.MAX_SESSIONS)]
    with pytest.raises(RuntimeError):
        hub.create("extra", "replay")
    sessions[3].end()
    hub.create("extra", "replay")
    assert hub.get(sessions[3].id) is None


def test_stopping_mid_summary_never_publishes_after_the_end(db):
    import time

    path, mid = db
    started = threading.Event()

    class Slow(FakeLLM):
        def stream(self, request):
            started.set()
            time.sleep(0.3)
            yield from super().stream(request)

    llm = Slow(script=[SUMMARY] * 5)
    settings = load_settings(llm_provider="fake")
    session_box = {}

    def slow_sleep(_seconds):
        if started.is_set():
            session_box["s"].stop()

    session = start_replay(
        LiveHub(),
        path,
        mid,
        speed=60,
        sleep=slow_sleep,
        summarizer_factory=lambda s: (
            session_box.setdefault("s", s),
            RollingSummarizer(s, path, lambda: llm, settings),
        )[1],
    )
    wait_ended(session)
    time.sleep(0.5)  # give a stray summary thread time to misbehave
    assert session.events[-1].type == "status" and session.events[-1].data["state"] == "ended"


def test_failed_refresh_does_not_swallow_the_final_summary(db):
    from meeting_copilot.rag.llm import LLMError

    path, _ = db
    calls = []

    class FlakyOnce(FakeLLM):
        def stream(self, request):
            calls.append(1)
            if len(calls) == 1:
                raise LLMError("gemini HTTP 503: high demand")
            yield from super().stream(request)

    llm = FlakyOnce(script=[SUMMARY])
    session = LiveHub().create("Планёрка", "replay")
    from meeting_copilot.audio import Channel
    from meeting_copilot.transcripts import StoredSegment

    session.add_segment(
        StoredSegment(
            Channel.ME,
            70,
            84,
            "Тогда фиксируем: релиз мобильного приложения переносим"
            " с первого декабря на 14 декабря.",
            "x",
        )
    )
    summarizer = RollingSummarizer(session, path, lambda: llm, load_settings(llm_provider="fake"))
    summarizer.maybe_run(force=True).join(5)  # fails: 503
    assert summarizer.words_at_last == 0
    summarizer.finish()  # the end of the meeting: the same words are still new
    assert len(calls) == 2
    assert [e.type for e in session.events if e.type in ("notice", "summary")] == [
        "notice",
        "summary",
    ]


# ------------------------------------------------------ rolling summary, the delta

DECISION = "Тогда фиксируем: релиз мобильного приложения переносим с первого декабря на 14 декабря."
CARRIED = (
    "САММАРИ:\n- Релиз перенесли, дальше регресс.\nРЕШЕНИЯ:\n"
    "- [01:10] Релиз 14 декабря | «релиз мобильного приложения переносим"
    " с первого декабря на 14 декабря»\n"
    "ЗАДАЧИ:\n- нет\n"
)


def line(t: float, text: str) -> StoredSegment:
    return StoredSegment(Channel.THEM, t, t + 5, text, text)


def summarizer_for(session, path, llm):
    return RollingSummarizer(session, path, lambda: llm, load_settings(llm_provider="fake"))


def sent_lines(request) -> list[str]:
    return [row.split(": ", 1)[1] for row in request.sources[0].text.splitlines()]


def test_a_refresh_sends_only_new_lines_after_a_short_overlap(db):
    path, _ = db
    session = LiveHub().create("Планёрка", "agent")
    said = [line(10.0 * i, f"реплика номер {i}") for i in range(1, 12)]
    said[6] = line(70.0, DECISION)  # [01:10], then four more lines
    for seq, seg in enumerate(said, start=1):
        session.publish_segment(seq, seg, final=True)
    llm = FakeLLM(script=[SUMMARY, CARRIED])
    summarizer = summarizer_for(session, path, llm)
    summarizer.maybe_run(force=True).join(5)
    assert DECISION in sent_lines(llm.requests[0])  # the first refresh reads everything

    new = [line(200.0 + i, f"новая реплика {i}") for i in range(2)]
    for seq, seg in enumerate(new, start=20):
        session.publish_segment(seq, seg, final=True)
    summarizer.maybe_run(force=True).join(5)
    second = llm.requests[1]
    overlap = [s.text for s in session.segments[-5:-2]]
    assert sent_lines(second) == [*overlap, *(s.text for s in new)]
    assert DECISION not in sent_lines(second)  # the start of the meeting is not resent
    assert "Предыдущее саммари" in second.question
    # The decision the model carried on is checked against the whole call: kept, with its time.
    decisions = session.summary.decisions
    assert [(d.text, d.timestamp) for d in decisions] == [("Релиз 14 декабря", "01:10")]
    assert [e.type for e in session.events].count("summary") == 2

    assert summarizer.maybe_run(force=True) is None  # nothing new: no call at all
    assert len(llm.requests) == 2


def test_a_cut_refresh_keeps_the_previous_summary_and_is_made_up_for_later(db):
    path, _ = db
    session = LiveHub().create("Звонок", "agent")
    session.publish_segment(1, line(70.0, DECISION), final=True)
    llm = FakeLLM(
        script=[SUMMARY, "САММАРИ:\n- Обрезано\nРЕШ", CARRIED],
        stop_reasons=["end_turn", "max_tokens"],
    )
    summarizer = summarizer_for(session, path, llm)
    summarizer.maybe_run(force=True).join(5)
    first = session.summary
    assert first.decisions and not first.truncated

    session.publish_segment(2, line(200.0, "новая реплика"), final=True)
    summarizer.maybe_run(force=True).join(5)
    # The start of the call lives only in the previous summary: it stays, marked incomplete.
    assert session.summary.truncated and session.summary.decisions == first.decisions
    assert session.events[-1].type == "summary" and session.events[-1].data["truncated"]

    summarizer.finish()  # the unseen line is still new, so the last refresh sends it again
    assert "новая реплика" in sent_lines(llm.requests[2])
    assert not session.summary.truncated
    assert [d.text for d in session.summary.decisions] == ["Релиз 14 декабря"]


def test_after_a_cut_first_summary_the_next_refresh_reads_everything_again(db):
    path, _ = db
    session = LiveHub().create("Звонок", "agent")
    session.publish_segment(1, line(70.0, DECISION), final=True)
    llm = FakeLLM(script=["САММАРИ:\n- Начало\nРЕШ", CARRIED], stop_reasons=["max_tokens"])
    summarizer = summarizer_for(session, path, llm)
    summarizer.maybe_run(force=True).join(5)
    assert session.summary.points == ["Начало"] and session.summary.truncated
    summarizer.finish()
    assert sent_lines(llm.requests[1]) == [DECISION]
    assert not session.summary.truncated and session.summary.decisions


def test_a_late_final_earlier_in_time_is_not_missed_by_the_delta(db):
    path, _ = db
    session = LiveHub().create("Звонок", "agent")
    for seq in range(1, 9):
        session.publish_segment(seq, line(10.0 * seq, f"реплика номер {seq}"), final=True)
    llm = FakeLLM(script=[SUMMARY, SUMMARY])
    summarizer = summarizer_for(session, path, llm)
    summarizer.maybe_run(force=True).join(5)
    # The other channel's phrase finishes late: it lands between lines 2 and 3 in time order.
    late = line(25.0, "поздняя фраза другого канала")
    session.publish_segment(9, late, final=True)
    assert session.segments.index(late) == 2
    summarizer.maybe_run(force=True).join(5)
    assert sent_lines(llm.requests[1]) == ["реплика номер 1", "реплика номер 2", late.text]


def test_a_failed_delta_is_sent_again_by_the_final_refresh(db):
    from meeting_copilot.rag.llm import LLMError

    path, _ = db
    calls = []

    class FailsSecond(FakeLLM):
        def stream(self, request):
            calls.append(request)
            if len(calls) == 2:
                raise LLMError("gemini HTTP 503: high demand")
            yield from super().stream(request)

    session = LiveHub().create("Звонок", "agent")
    first = [line(10.0 * i, f"реплика номер {i}") for i in range(1, 5)]
    for seq, seg in enumerate(first, start=1):
        session.publish_segment(seq, seg, final=True)
    summarizer = summarizer_for(session, path, FailsSecond(script=[SUMMARY, SUMMARY]))
    summarizer.maybe_run(force=True).join(5)
    summarized = dict(summarizer._summarized)
    words = summarizer.words_at_last

    missed = [line(100.0 + i, f"пропущенная реплика {i}") for i in range(2)]
    for seq, seg in enumerate(missed, start=10):
        session.publish_segment(seq, seg, final=True)
    summarizer.maybe_run(force=True).join(5)  # fails: 503
    assert summarizer._summarized == summarized and summarizer.words_at_last == words

    later = line(200.0, "реплика после сбоя")
    session.publish_segment(20, later, final=True)
    summarizer.finish()
    assert len(calls) == 3
    tail = [s.text for s in first[-3:]]
    assert sent_lines(calls[2]) == [*tail, *(s.text for s in missed), later.text]
    assert [e.type for e in session.events if e.type in ("notice", "summary")] == [
        "summary",
        "notice",
        "summary",
    ]


# --------------------------------------------------------------------- snapshot


def busy_call(notices: int = 7):
    """A call with drafts, finals, an echo taken back, a summary and many notices."""
    from meeting_copilot.rag.summary import parse_summary

    session = LiveHub().create("Созвон", "agent")
    session.publish("status", {"state": "live", "title": "Созвон", "source": "agent"})
    session.publish_segment(1, line(10.0, "черно"), final=False)
    session.publish_segment(1, line(10.0, "черновик стал финалом"), final=True)
    session.publish_segment(2, line(30.0, "эхо колонок"), final=True)
    session.withdraw_segment(2)
    session.publish_segment(3, line(40.0, "пока черновик"), final=False)
    session.publish_segment(4, line(20.0, "поздний финал раньше по времени"), final=True)
    session.summary = parse_summary(SUMMARY, [line(70.0, DECISION)])
    session.publish("summary", {"points": session.summary.points})
    for i in range(notices):
        session.publish("notice", {"level": "warning", "message": f"уведомление {i}"})
    return session


def test_a_snapshot_is_the_screen_the_events_so_far_leave():
    assert LiveHub().create("Пусто", "agent").snapshot() is None  # no events yet
    session = busy_call()
    last, screen = session.snapshot()
    assert last == len(session.events)
    assert (screen["state"], screen["title"], screen["source"]) == ("live", "Созвон", "agent")
    assert screen["meeting_id"] is None  # not saved yet
    assert [(s["id"], s["text"], s["final"]) for s in screen["segments"]] == [
        (1, "черновик стал финалом", True),
        (4, "поздний финал раньше по времени", True),
        (3, "пока черновик", False),
    ]  # in time order; the echo taken back is gone, the draft is shown as a draft
    assert screen["summary"]["decisions"][0]["timestamp"] == "01:10"
    assert [n["message"] for n in screen["notices"]] == [f"уведомление {i}" for i in range(2, 7)]

    session.meeting_id = 42
    session.end(meeting_id=42)
    last, screen = session.snapshot()
    assert (last, screen["state"], screen["meeting_id"]) == (len(session.events), "ended", 42)


def test_a_replays_snapshot_shows_its_segments_but_no_saved_meeting(db):
    path, mid = db
    session = start_replay(
        LiveHub(), path, mid, speed=60, sleep=lambda s: None, summarizer_factory=None
    )
    wait_ended(session)
    _, screen = session.snapshot()
    assert len(screen["segments"]) == 13
    assert screen["state"] == "ended"
    assert screen["meeting_id"] is None  # the replayed meeting is not "saved as" anything


# ------------------------------------------------------------- security audit F09


def test_stopping_a_replay_ends_it_without_waiting_out_the_pause(db):
    """A stopped replay used to sleep out its pause (up to MAX_REPLAY_GAP_S per segment)
    and keep its thread and hub slot meanwhile."""
    import time

    path, mid = db
    session = start_replay(LiveHub(), path, mid, speed=0.5, summarizer_factory=None)
    session.events_after(1, timeout=5)  # the first segment is out, a long pause follows
    started = time.monotonic()
    session.stop()
    wait_ended(session)
    assert time.monotonic() - started < 1.0


def test_a_full_hub_replaces_the_owners_session_instead_of_failing():
    """Starting a replay stops the visitor's previous one; that must not happen before the
    hub is known to have room, or the visitor loses the old session and gets no new one."""
    from meeting_copilot import live

    hub = LiveHub(one_per_owner=True)
    others = [hub.create(str(i), "replay", owner=f"o{i}") for i in range(live.MAX_SESSIONS - 1)]
    mine = hub.create("mine", "replay", owner="alice")
    new = hub.create("new", "replay", owner="alice")
    assert mine.stopped and new.running
    assert not any(s.stopped for s in others)


def test_running_sessions_are_capped_per_address():
    from meeting_copilot.live import LiveError

    hub = LiveHub(one_per_owner=True, per_address=2)
    mine = hub.create("mine", "replay", owner="alice", address="10.0.0.2")
    for visitor_id in ("v1", "v2"):  # made-up visitor ids, one address
        hub.create(visitor_id, "replay", owner=visitor_id, address="10.0.0.1")
    with pytest.raises(LiveError) as refused:
        hub.create("third", "replay", owner="alice", address="10.0.0.1")
    assert refused.value.per_address
    assert mine.running  # a refused start leaves the visitor's own session alone
    hub.create("v1 again", "replay", owner="v1", address="10.0.0.1")  # replaces v1's own
    other = hub.create("elsewhere", "replay", owner="bob", address="10.0.0.3")
    assert other.running


def test_a_hub_full_of_running_sessions_refuses_as_busy():
    from meeting_copilot import live
    from meeting_copilot.live import LiveError

    hub = LiveHub(one_per_owner=True, per_address=2)
    for i in range(live.MAX_SESSIONS):
        hub.create(str(i), "replay", owner=f"o{i}", address=f"10.0.0.{i}")
    with pytest.raises(LiveError) as refused:
        hub.create("extra", "replay", owner="x", address="10.0.1.1")
    assert not refused.value.per_address


def test_live_session_keeps_finals_in_time_order_and_can_take_one_back():
    session = LiveHub().create("Звонок", "agent")
    later = StoredSegment(Channel.ME, 5.0, 6.0, "второе", "второе")
    earlier = StoredSegment(Channel.THEM, 1.0, 2.0, "первое", "первое")
    session.publish_segment(1, later, final=False)
    assert session.segments == []  # a draft is not part of the meeting
    session.publish_segment(1, later, final=True)
    session.publish_segment(2, earlier, final=True)
    assert session.segments == [earlier, later]
    revised = StoredSegment(Channel.THEM, 1.0, 2.5, "первое, исправлено", "первое")
    session.publish_segment(2, revised, final=True)
    assert session.segments == [revised, later]

    event = session.withdraw_segment(1)
    assert (event.data["id"], event.data["label"], event.data["text"]) == (1, "Я", "")
    assert event.data["final"] is True
    assert session.segments == [revised]
    assert session.withdraw_segment(99) is None

    a = StoredSegment(Channel.ME, 9.0, 9.5, "да", "да")
    b = StoredSegment(Channel.ME, 9.0, 9.5, "да", "да")  # equal, but another phrase
    session.publish_segment(3, a, final=True)
    session.publish_segment(4, b, final=True)
    session.withdraw_segment(4)
    assert len(session.segments) == 2 and session.segments[-1] is a


def test_the_word_count_follows_finals_as_they_come_change_and_go():
    session = LiveHub().create("Звонок", "agent")

    def recount() -> int:
        return sum(len(s.text.split()) for s in session.segments)

    session.add_segment(StoredSegment(Channel.THEM, 0.0, 1.0, "добрый день всем", "добрый"))
    assert session.word_count == 3
    draft = StoredSegment(Channel.ME, 2.0, 3.0, "релиз в", "релиз в")
    session.publish_segment(2, draft, final=False)
    assert session.word_count == 3  # a draft is not part of the meeting yet
    final = StoredSegment(Channel.ME, 2.0, 3.5, "релиз в пятницу утром", "релиз")
    session.publish_segment(2, final, final=True)
    assert session.word_count == 7 == recount()
    revised = StoredSegment(Channel.ME, 2.0, 3.5, "релиз в четверг", "релиз")
    session.publish_segment(2, revised, final=True)  # the same phrase, transcribed again
    assert session.word_count == 6 == recount()
    session.withdraw_segment(2)  # an echo taken back
    assert session.word_count == 3 == recount()
    session.withdraw_segment(2)  # twice: nothing more to take
    assert session.word_count == 3

    # The rolling summary asks for the count on every phrase: it is never recounted.
    summarizer = summarizer_for(session, Path("unused.sqlite3"), FakeLLM())
    assert summarizer._words() == 3
