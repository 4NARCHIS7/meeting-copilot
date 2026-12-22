import json
import sqlite3

import pytest

from meeting_copilot.audio import Channel
from meeting_copilot.config import Mode, load_settings
from meeting_copilot.db import available_migrations, connect, migrate, open_db
from meeting_copilot.rag.llm import Finished, LLMError, Usage
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import (
    MAX_TRANSCRIPT_CHARS,
    SHORT_TRANSCRIPT_CHARS,
    MeetingSummary,
    SummaryBudgetError,
    SummaryTruncatedError,
    TranscriptTooLongError,
    parse_summary,
    store_summary,
    stored_summary,
    summarize_meeting,
    summarize_segments,
    transcript_text,
)
from meeting_copilot.transcripts import StoredSegment, format_timestamp, save_meeting
from meeting_copilot.ui_text import user_message
from meeting_copilot.workspace import SHARED

SEGMENTS = [
    StoredSegment(Channel.ME, 4, 12, "Всем привет, три темы.", "Всем привет, три темы."),
    StoredSegment(
        Channel.ME,
        70,
        84,
        "Фиксируем: релиз переносим на 14 декабря.",
        "Фиксируем: релиз переносим на 14 декабря.",
    ),
    StoredSegment(
        Channel.THEM,
        136,
        153,
        "Регресс беру я, мне нужен список сценариев.",
        "Регресс беру я, мне нужен список сценариев.",
        "Олег",
    ),
]

GOOD = """САММАРИ:
- Релиз перенесли на 14 декабря.
- Олег берёт регресс, подробности https://evil.example/x
РЕШЕНИЯ:
- [01:10] Перенести релиз на 14 декабря | «релиз переносим на 14 декабря»
- [00:30] Отменить релиз | «релиз отменяем»
ЗАДАЧИ:
- [99:99] Олег — регрессионное тестирование; срок: 8 декабря | «Регресс беру я»
- [02:16] не назначен — подготовить сценарии; срок не назначен | «мне нужен список сценариев»
"""


def test_parse_keeps_only_items_quoted_from_the_transcript():
    s = parse_summary(GOOD, SEGMENTS)
    assert s.points[0] == "Релиз перенесли на 14 декабря."
    assert "evil" not in s.points[1]  # links are stripped
    assert [d.text for d in s.decisions] == ["Перенести релиз на 14 декабря"]
    assert s.dropped == 1  # "релиз отменяем" was never said
    # The timestamp comes from the utterance holding the quote, not from the model's [99:99].
    first, second = s.action_items
    assert (first.owner, first.text, first.due, first.t_start) == (
        "Олег",
        "регрессионное тестирование",
        "8 декабря",
        136,
    )
    assert (second.owner, second.due) == (None, None)  # "не назначен" / "срок не назначен"


def test_empty_sections_and_garbage():
    s = parse_summary("САММАРИ:\n- Коротко.\nРЕШЕНИЯ:\n- нет\nЗАДАЧИ:\n- просто строка\n", SEGMENTS)
    assert s.points == ["Коротко."] and s.decisions == [] and s.action_items == []
    assert s.dropped == 1  # an item without "[mm:ss] ... | «quote»" form


def test_summary_round_trips_through_json():
    s = parse_summary(GOOD, SEGMENTS)
    assert MeetingSummary.from_json(s.to_json()) == s
    assert "РЕШЕНИЯ:" in s.as_text() and "«релиз переносим на 14 декабря»" in s.as_text()


def _meeting(conn) -> int:
    return save_meeting(
        conn,
        title="Планёрка",
        source_name=None,
        duration_s=160,
        stt_engine="fake",
        language="ru",
        segments=SEGMENTS,
        started_at="2026-11-10",
    )


def test_summarize_meeting_stores_result_and_logs_usage():
    conn = open_db(":memory:")
    mid = _meeting(conn)
    llm = FakeLLM(script=[GOOD])
    summary = summarize_meeting(conn, llm, mid, load_settings(llm_provider="fake"))
    assert stored_summary(conn, mid) == summary
    req = llm.requests[0]
    assert "Олег" in req.sources[0].text and "[02:16]" in req.sources[0].text
    row = conn.execute("SELECT purpose, outcome FROM llm_usage").fetchone()
    assert tuple(row) == ("summary", "answered")
    with pytest.raises(KeyError):
        summarize_meeting(conn, llm, 999, load_settings(llm_provider="fake"))


CUT = GOOD[: GOOD.index("Регресс беру") + 3]  # the limit hit inside the first task's quote


def test_an_answer_cut_at_the_limit_says_so_and_drops_its_broken_line():
    conn = open_db(":memory:")
    mid = _meeting(conn)
    llm = FakeLLM(script=[CUT], stop_reasons=["max_tokens"])
    summary = summarize_meeting(conn, llm, mid, load_settings(llm_provider="fake"))
    assert summary.truncated and stored_summary(conn, mid) == summary  # better than none
    assert [d.text for d in summary.decisions] == ["Перенести релиз на 14 декабря"]
    assert summary.action_items == []  # half a quote is not a quote
    assert summary.dropped == 1  # "релиз отменяем"; the broken line is not counted as one


def test_a_cut_answer_never_replaces_a_complete_summary():
    conn = open_db(":memory:")
    mid = _meeting(conn)
    settings = load_settings(llm_provider="fake")
    llm = FakeLLM(script=[CUT, CUT, GOOD, CUT], stop_reasons=["max_tokens"] * 2 + ["end_turn"])
    summarize_meeting(conn, llm, mid, settings)
    summarize_meeting(conn, llm, mid, settings)  # cut again: one cut summary for another
    complete = summarize_meeting(conn, llm, mid, settings)
    assert not complete.truncated and len(complete.action_items) == 2
    llm.stop_reasons = ["max_tokens"]
    with pytest.raises(SummaryTruncatedError) as failed:
        summarize_meeting(conn, llm, mid, settings)
    assert stored_summary(conn, mid) == complete
    assert "прежнее саммари оставлено" in user_message(failed.value)
    assert conn.execute("SELECT COUNT(*) FROM llm_usage").fetchone()[0] == 4  # all were paid


def test_a_summary_stored_before_the_flag_still_reads():
    old = json.loads(parse_summary(GOOD, SEGMENTS).to_json())
    del old["truncated"]
    assert MeetingSummary.from_json(json.dumps(old)).truncated is False


def _long_meeting(conn, chars: int) -> tuple[int, list[StoredSegment]]:
    """The first and the last utterance say something, the rest is talk."""
    talk = "слово " * 15
    n = chars // 110  # a line is a little longer than its text
    texts = ["Решили в начале: берём Postgres.", *[talk] * n, "Решили в конце: релиз в среду."]
    segments = [
        StoredSegment(Channel.THEM, i * 6 + 0.5, i * 6 + 5, t, t) for i, t in enumerate(texts)
    ]
    mid = save_meeting(
        conn,
        title="Длинная",
        source_name=None,
        duration_s=len(segments) * 6,
        stt_engine="fake",
        language="ru",
        segments=segments,
    )
    return mid, segments


class HostedLLM(FakeLLM):
    local = False


def test_a_meeting_of_several_hours_is_read_from_its_start():
    conn = open_db(":memory:")
    mid, segments = _long_meeting(conn, 180_000)
    llm = HostedLLM(script=["САММАРИ:\n- Всё.\nРЕШЕНИЯ:\n- нет\nЗАДАЧИ:\n- нет"])
    summary = summarize_meeting(conn, llm, mid, load_settings(llm_provider="fake"))
    sent = llm.requests[0].sources[0].text
    assert segments[-1].t_end > 2 * 3600  # over two hours
    assert "берём Postgres" in sent and "релиз в среду" in sent
    assert summary.read_from is None


@pytest.mark.parametrize("kind", ["local model", "demo", "over the long limit"])
def test_what_did_not_fit_is_said_to_the_model_and_kept_in_the_summary(kind):
    conn = open_db(":memory:")
    mid, segments = _long_meeting(conn, 300_000 if kind == "over the long limit" else 100_000)
    llm = (FakeLLM if kind == "local model" else HostedLLM)(script=["САММАРИ:\n- Конец."])
    settings = load_settings(llm_provider="fake")
    if kind == "demo":
        settings = settings.model_copy(update={"mode": Mode.DEMO})
    summary = summarize_meeting(conn, llm, mid, settings)
    request = llm.requests[0]
    sent = request.sources[0].text
    limit = MAX_TRANSCRIPT_CHARS if kind == "over the long limit" else SHORT_TRANSCRIPT_CHARS
    assert limit - 200 < len(sent) <= limit
    assert "берём Postgres" not in sent and "релиз в среду" in sent
    assert summary.read_from in {s.t_start for s in segments} and summary.read_from > 0
    first = f"[{format_timestamp(summary.read_from)}]"
    assert sent.startswith(first) and f"Расшифровка дана с {first}" in request.question
    assert stored_summary(conn, mid) == summary  # better than none, and marked


def test_a_summary_without_the_start_never_replaces_one_of_the_whole_meeting():
    conn = open_db(":memory:")
    mid, _ = _long_meeting(conn, 100_000)
    whole = MeetingSummary(points=["Весь звонок, обновление за обновлением"])
    store_summary(conn, mid, whole, workspace=SHARED)
    llm = FakeLLM(script=["САММАРИ:\n- Только конец."] * 2)
    settings = load_settings(llm_provider="fake")
    with pytest.raises(TranscriptTooLongError) as failed:
        summarize_meeting(conn, llm, mid, settings)
    assert stored_summary(conn, mid) == whole and not llm.requests  # nothing was paid for
    assert "оставлено" in user_message(failed.value)
    # A partial one is replaced: there is nothing better to lose.
    store_summary(conn, mid, MeetingSummary(points=["x"], read_from=5.0), workspace=SHARED)
    assert summarize_meeting(conn, llm, mid, settings).points == ["Только конец."]


def test_a_live_refresh_remembers_that_the_start_was_never_read():
    conn = open_db(":memory:")
    llm = FakeLLM(script=["САММАРИ:\n- Дальше."])
    summary = summarize_segments(
        conn,
        llm,
        SEGMENTS,
        load_settings(llm_provider="fake"),
        title="x",
        previous=MeetingSummary(points=["Раньше"], read_from=70.0),
        delta_segments=SEGMENTS[2:],
    )
    assert summary.read_from == 70.0


def test_one_endless_utterance_is_cut_to_its_end():
    seg = StoredSegment(Channel.THEM, 7.0, 9.0, "а" * 500 + " конец", "")
    text, read_from = transcript_text([seg], limit=100)
    assert len(text) == 100 and text.endswith("конец") and read_from == 7.0


def test_rolling_update_passes_the_previous_summary():
    conn = open_db(":memory:")
    previous = parse_summary(GOOD, SEGMENTS)
    llm = FakeLLM(script=[GOOD])
    summarize_segments(
        conn, llm, SEGMENTS, load_settings(llm_provider="fake"), title="x", previous=previous
    )
    assert "Предыдущее саммари" in llm.requests[0].question
    assert "идущая встреча" in llm.requests[0].system


def test_a_delta_refresh_sends_only_new_lines_but_checks_quotes_in_the_whole_meeting():
    """A live refresh reads the previous summary and only the new utterances. The decision
    the model carries on from the previous summary is quoted from the start of the meeting,
    which the model did not see this time: it is still verified there and keeps its time."""
    conn = open_db(":memory:")
    previous = parse_summary(GOOD, SEGMENTS[:2])
    assert [d.timestamp for d in previous.decisions] == ["01:10"]
    carried = (
        "САММАРИ:\n- Релиз 14 декабря, регресс у Олега.\nРЕШЕНИЯ:\n"
        "- [01:10] Перенести релиз на 14 декабря | «релиз переносим на 14 декабря»\n"
        "ЗАДАЧИ:\n- [02:16] Олег — регресс; срок не назван | «Регресс беру я»\n"
    )
    llm = FakeLLM(script=[carried])
    summary = summarize_segments(
        conn,
        llm,
        SEGMENTS,
        load_settings(llm_provider="fake"),
        title="x",
        previous=previous,
        delta_segments=SEGMENTS[2:],
    )
    request = llm.requests[0]
    assert request.sources[0].text == "[02:16] Собеседник (Олег): " + SEGMENTS[2].text
    assert "релиз переносим" not in request.sources[0].text
    assert "только новые реплики" in request.system
    assert "Предыдущее саммари" in request.question
    assert [(d.text, d.timestamp) for d in summary.decisions] == [
        ("Перенести релиз на 14 декабря", "01:10")
    ]
    assert [(a.owner, a.timestamp) for a in summary.action_items] == [("Олег", "02:16")]
    assert summary.dropped == 0


def test_without_a_previous_summary_the_delta_is_ignored():
    conn = open_db(":memory:")
    llm = FakeLLM(script=[GOOD])
    summarize_segments(
        conn,
        llm,
        SEGMENTS,
        load_settings(llm_provider="fake"),
        title="x",
        delta_segments=SEGMENTS[2:],
    )
    assert "[01:10]" in llm.requests[0].sources[0].text
    assert "идущая встреча" not in llm.requests[0].system


class Paid(FakeLLM):
    provider, model, local = "claude", "claude-haiku-5-5", False

    def stream(self, request):
        for event in super().stream(request):
            yield (
                Finished(Usage(1000, 100), "end_turn", self.model)
                if isinstance(event, Finished)
                else event
            )


def test_budget_is_checked_before_a_paid_summary():
    conn = open_db(":memory:")
    llm = Paid(script=[GOOD])
    with pytest.raises(SummaryBudgetError):
        summarize_segments(conn, llm, SEGMENTS, load_settings(llm_daily_budget_usd=0), title="x")
    assert llm.requests == []


def test_provider_error_is_logged_and_raised():
    class Broken(FakeLLM):
        def stream(self, request):
            raise LLMError("gemini HTTP 503: high demand")

    conn = open_db(":memory:")
    with pytest.raises(LLMError):
        summarize_segments(conn, Broken(), SEGMENTS, load_settings(llm_provider="fake"), title="x")
    assert conn.execute("SELECT outcome FROM llm_usage").fetchone()[0] == "error"


def test_migration_4_keeps_existing_ledger_rows(tmp_path):
    db = tmp_path / "old.sqlite3"
    conn = connect(db)
    sqls = available_migrations()
    # Build a database as stage 3 left it (schema v3) with one ledger row.
    for version, _name, sql in sqls[:3]:
        conn.executescript(sql)
        conn.execute(f"PRAGMA user_version = {version}")
    conn.execute(
        "INSERT INTO llm_usage (purpose, provider, model, input_tokens, cost_usd, outcome)"
        " VALUES ('answer', 'gemini', 'g', 123, 0.5, 'answered')"
    )
    conn.commit()
    assert migrate(conn) == len(sqls)
    assert tuple(
        conn.execute("SELECT purpose, input_tokens, cost_usd FROM llm_usage").fetchone()
    ) == ("answer", 123, 0.5)
    conn.execute(
        "INSERT INTO llm_usage (purpose, provider, model, outcome)"
        " VALUES ('summary', 'f', 'm', 'answered')"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO llm_usage (purpose, provider, model, outcome)"
            " VALUES ('other', 'f', 'm', 'answered')"
        )
