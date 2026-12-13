"""Zero-cost demo content: cached example answers and cached replay summaries.

``mc seed-demo`` runs the real pipeline once and stores what it produced:
* the "sources" and "answer" events for each example question (shown as buttons under the
  question box). A visitor who clicks one gets exactly that answer, at no cost, even when
  the daily budget is used up;
* the rolling summaries of each archive meeting at the points where a live replay would
  refresh them. ``CachedSummarizer`` publishes them during a replay instead of calling
  the model, so replaying the archive never spends anything.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from meeting_copilot.live import LiveSession, summary_payload
from meeting_copilot.rag.answer import AskEvent
from meeting_copilot.rag.summary import MeetingSummary


def question_key(question: str) -> str:
    """Case, "ё" and spacing do not matter; neither does a trailing "?"."""
    text = " ".join(question.lower().replace("ё", "е").split())
    return re.sub(r"[\s?!.]+$", "", text)


# ----------------------------------------------------------------------- answers


def store_answer(
    conn: sqlite3.Connection, question: str, position: int, events: list[AskEvent]
) -> None:
    by_type = {e.type: e.data for e in events}
    if "answer" not in by_type:
        raise ValueError("only a finished answer (or refusal) can be cached")
    payload = {"sources": by_type.get("sources", {"sources": []}), "answer": by_type["answer"]}
    with conn:
        conn.execute(
            "INSERT INTO demo_answers (question_key, question, position, payload)"
            " VALUES (?, ?, ?, ?) ON CONFLICT (question_key) DO UPDATE SET"
            " question = excluded.question, position = excluded.position,"
            " payload = excluded.payload,"
            " created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
            (question_key(question), question, position, json.dumps(payload, ensure_ascii=False)),
        )


def cached_answer(conn: sqlite3.Connection, question: str) -> list[AskEvent] | None:
    row = conn.execute(
        "SELECT payload FROM demo_answers WHERE question_key = ?", (question_key(question),)
    ).fetchone()
    if row is None:
        return None
    payload = json.loads(row[0])
    answer: dict[str, Any] = payload["answer"]
    answer["cached"] = True
    if answer.get("usage"):
        answer["usage"]["cost_usd"] = 0.0  # this visitor's answer cost nothing
    answer["ttft_ms"] = None
    answer["latency_ms"] = None
    return [AskEvent("sources", payload["sources"]), AskEvent("answer", answer)]


def example_questions(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT question FROM demo_answers ORDER BY position, question")
    return [r[0] for r in rows]


# ------------------------------------------------------------------ replay summaries


def store_replay_summaries(
    conn: sqlite3.Connection, meeting_id: int, checkpoints: dict[int, MeetingSummary]
) -> None:
    with conn:
        conn.execute("DELETE FROM replay_summaries WHERE meeting_id = ?", (meeting_id,))
        conn.executemany(
            "INSERT INTO replay_summaries (meeting_id, upto_segment, content) VALUES (?, ?, ?)",
            [(meeting_id, upto, s.to_json()) for upto, s in sorted(checkpoints.items())],
        )


def replay_summaries(conn: sqlite3.Connection, meeting_id: int) -> dict[int, MeetingSummary]:
    rows = conn.execute(
        "SELECT upto_segment, content FROM replay_summaries WHERE meeting_id = ?"
        " ORDER BY upto_segment",
        (meeting_id,),
    ).fetchall()
    return {r[0]: MeetingSummary.from_json(r[1]) for r in rows}


class CachedSummarizer:
    """Drop-in for ``live.RollingSummarizer`` in a replay of an archive meeting: publishes
    the stored summary for "the first N utterances" once N utterances have been played."""

    def __init__(self, session: LiveSession, checkpoints: dict[int, MeetingSummary]):
        self.session = session
        self.pending = sorted(checkpoints.items())
        self._said_missing = False

    def maybe_run(self, *, force: bool = False) -> None:
        if not self.pending and not self.session.summary and not self._said_missing:
            self._said_missing = True  # after the session's "live" status, not before it
            self.session.publish(
                "notice",
                {"level": "info", "message": "Для этой встречи саммари не подготовлено."},
            )
        played = len(self.session.segments)
        latest = None
        while self.pending and (force or self.pending[0][0] <= played):
            latest = self.pending.pop(0)[1]
        if latest is not None:  # several checkpoints at once (a skip): publish the newest
            self.session.summary = latest
            self.session.publish("summary", summary_payload(latest))

    def finish(self, *, final: bool = True, timeout: float = 0.0) -> None:  # noqa: ARG002 - as RollingSummarizer
        if final:
            self.maybe_run(force=True)
