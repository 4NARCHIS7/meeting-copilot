"""Stage 5: the daily budget is a hard cap even when requests arrive at the same moment."""

import sqlite3
import threading
import time

import pytest

from meeting_copilot.config import load_settings
from meeting_copilot.db import connect, open_db
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.store import ingest_document
from meeting_copilot.rag import usage as ledger
from meeting_copilot.rag.answer import ask
from meeting_copilot.rag.llm import LLMError, Usage
from meeting_copilot.rag.providers.fake import FakeLLM
from meeting_copilot.rag.summary import SummaryBudgetError, summarize_segments
from meeting_copilot.transcripts import parse_transcript

RELEASE = "Релиз мобильного приложения переносим на 14 декабря из-за бага оплаты."
QUESTION = "Когда релиз мобильного приложения?"


def priced(**overrides):
    # $1250 per million output tokens and nothing for input: the worst case of one answer
    # (800 output tokens) is exactly $1.00, whatever the prompt length.
    base = {
        "llm_provider": "fake",
        "rag_min_cosine": 0.0,
        "llm_price_input_per_mtok": 0.0,
        "llm_price_output_per_mtok": 1250.0,
        "llm_max_output_tokens": 800,
    }
    return load_settings(**{**base, **overrides})


class PricedLLM(FakeLLM):
    """An "openai-compatible" model: the ledger prices it from the MC_LLM_PRICE_* settings."""

    provider = "openai-compatible"
    model = "priced"
    local = False

    def __init__(self, gate: threading.Event | None = None, fail: bool = False):
        super().__init__()
        self.gate = gate
        self.fail = fail
        self.waiting = 0
        self.calls = 0
        self._lock = threading.Lock()

    def stream(self, request):
        with self._lock:
            self.calls += 1
            self.waiting += 1
        if self.gate is not None:
            assert self.gate.wait(10)
        if self.fail:
            raise LLMError("provider is down")
        yield from super().stream(request)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "kb.sqlite3"
    conn = open_db(path)
    doc = tmp_path / "release.txt"
    doc.write_text(RELEASE, encoding="utf-8")
    ingest_document(conn, FakeEmbedder(), doc, max_bytes=2**20)
    conn.close()
    return path


def open_reservations(path):
    with connect(path) as conn:
        return conn.execute("SELECT COUNT(*) FROM llm_reservations").fetchone()[0]


def test_parallel_reservations_never_exceed_the_budget(db_path):
    barrier = threading.Barrier(12)
    granted: list[int] = []

    def worker():
        conn = connect(db_path, check_same_thread=False)
        barrier.wait()
        rid = ledger.reserve(conn, 0.3, budget=1.0)
        if rid is not None:
            granted.append(rid)
        conn.close()

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(granted) == 3  # 3 x 0.3 fits into 1.0, a fourth would not
    with connect(db_path) as conn:
        assert ledger.committed_today(conn) == pytest.approx(0.9)


def test_parallel_questions_spend_at_most_the_budget(db_path):
    gate = threading.Event()
    llm = PricedLLM(gate)
    settings = priced(llm_daily_budget_usd=2.5)  # room for two worst cases of $1.00
    answers: list[dict] = []

    def worker():
        conn = connect(db_path, check_same_thread=False)
        for event in ask(conn, FakeEmbedder(), llm, QUESTION, settings):
            if event.type == "answer":
                answers.append(event.data)
        conn.close()

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    # The two admitted calls hold their reservations until every other request was refused.
    deadline = time.monotonic() + 10
    while len(answers) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert llm.calls == 2
    assert sorted(a["reason"] for a in answers) == ["budget_exhausted"] * 4
    gate.set()
    for t in threads:
        t.join()
    assert [a["refused"] for a in answers].count(False) == 2
    with connect(db_path) as conn:
        assert ledger.spent_today(conn) <= 2.5
        assert ledger.committed_today(conn) == pytest.approx(ledger.spent_today(conn))
    assert open_reservations(db_path) == 0


def test_a_finished_call_frees_its_reservation(db_path):
    conn = connect(db_path)
    events = list(
        ask(conn, FakeEmbedder(), PricedLLM(), QUESTION, priced(llm_daily_budget_usd=1.0))
    )
    answer = events[-1].data
    assert not answer["refused"] and answer["usage"]["cost_usd"] < 0.1
    assert open_reservations(db_path) == 0
    # Only the real cost stays booked, so the next question fits again.
    events = list(
        ask(conn, FakeEmbedder(), PricedLLM(), QUESTION, priced(llm_daily_budget_usd=1.2))
    )
    assert not events[-1].data["refused"]


def test_provider_error_frees_the_reservation(db_path):
    conn = connect(db_path)
    events = list(ask(conn, FakeEmbedder(), PricedLLM(fail=True), QUESTION, priced()))
    assert events[-1].type == "error"
    assert open_reservations(db_path) == 0
    assert conn.execute("SELECT outcome, cost_usd FROM llm_usage").fetchone()[:] == ("error", 0.0)


def test_abandoned_stream_is_billed_by_estimate(db_path):
    """The browser closes the tab mid-answer: the tokens were spent, the budget must know."""
    conn = connect(db_path)
    stream = ask(conn, FakeEmbedder(), PricedLLM(), QUESTION, priced())
    assert next(e for e in stream if e.type == "delta")
    stream.close()  # what the web server does when the client disconnects
    assert open_reservations(db_path) == 0
    row = conn.execute("SELECT outcome, tokens_estimated, cost_usd FROM llm_usage").fetchone()
    assert row["outcome"] == "error" and row["tokens_estimated"] == 1 and row["cost_usd"] > 0


def test_stale_reservations_of_a_crashed_process_stop_counting(db_path):
    conn = connect(db_path)
    with conn:
        conn.execute(
            "INSERT INTO llm_reservations (created_at, amount_usd)"
            " VALUES (strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-1 hour'), 5.0)"
        )
    assert ledger.committed_today(conn) == 0
    rid = ledger.reserve(conn, 0.5, budget=1.0)
    assert rid is not None
    assert open_reservations(db_path) == 1  # the stale row was cleaned up
    ledger.release(conn, rid)
    ledger.release(conn, rid)  # idempotent
    assert open_reservations(db_path) == 0


def test_summary_reserves_and_releases(db_path):
    conn = connect(db_path)
    segments = parse_transcript("[00:01] Я: Релиз переносим.", default_title="t").segments
    llm = PricedLLM(fail=True)
    with pytest.raises(LLMError):
        summarize_segments(conn, llm, segments, priced(llm_daily_budget_usd=10), title="t")
    assert open_reservations(db_path) == 0
    with pytest.raises(SummaryBudgetError):
        summarize_segments(conn, PricedLLM(), segments, priced(llm_daily_budget_usd=0.5), title="t")
    assert open_reservations(db_path) == 0


def test_usage_record_without_reservation_still_works(db_path):
    conn = connect(db_path)
    ledger.record(
        conn,
        purpose="answer",
        provider="p",
        model="m",
        usage=Usage(1, 1),
        cost=0.25,
        latency_ms=1,
        ttft_ms=None,
        outcome="answered",
    )
    assert ledger.committed_today(conn) == pytest.approx(0.25)


def test_a_ledger_failure_while_closing_an_abandoned_stream_does_not_raise(db_path, monkeypatch):
    conn = connect(db_path)
    stream = ask(conn, FakeEmbedder(), PricedLLM(), QUESTION, priced())
    next(e for e in stream if e.type == "delta")

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(ledger, "record", broken)
    stream.close()  # must not raise inside the web server's cleanup
    # The reservation stays until it goes stale; it never blocks the budget for longer.
    assert open_reservations(db_path) == 1


# --------------------------------------------------------- audit F04: the worst case


def _reserved_input_tokens(monkeypatch) -> list[int]:
    """Input tokens of each cost the ledger computes; the first one is the reservation."""
    seen: list[int] = []
    real = ledger.cost_usd

    def spy(usage, price, model=""):
        seen.append(usage.input_tokens)
        return real(usage, price, model)

    monkeypatch.setattr(ledger, "cost_usd", spy)
    return seen


EXPENSIVE = "𓀀" * 300  # 4 UTF-8 bytes each, and several tokens each, not one per 3 characters


def test_an_answer_reserves_for_text_written_to_be_expensive(db_path, monkeypatch):
    """Audit F04: "3 characters per token" is beaten by rare characters; the reservation
    must hold the worst case, at most one token per UTF-8 byte."""
    from meeting_copilot.rag.prompt import SYSTEM_MARKERS

    seen = _reserved_input_tokens(monkeypatch)
    question = f"Когда релиз? {EXPENSIVE}"
    list(ask(connect(db_path), FakeEmbedder(), PricedLLM(), question, priced()))
    assert seen[0] >= len(question.encode()) + len(SYSTEM_MARKERS.encode())


def test_a_summary_reserves_for_text_written_to_be_expensive(db_path, monkeypatch):
    seen = _reserved_input_tokens(monkeypatch)
    text = f"[00:01] Я: Релиз переносим. {EXPENSIVE}"
    segments = parse_transcript(text, default_title="t").segments
    settings = priced(llm_daily_budget_usd=10)
    summarize_segments(connect(db_path), PricedLLM(), segments, settings, title="t")
    assert seen[0] >= len(EXPENSIVE.encode())
