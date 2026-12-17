"""``mc seed-demo``: the demo archive and its zero-cost cache.

1. Import the corpus (fictional meetings and documents) into the shared archive. Free.
2. With the configured model, once: a summary of every archive meeting, the rolling
   summaries a live replay will show, and answers to the example questions.

Every step skips what is already there, so running it twice spends nothing the second time;
``refresh=True`` recomputes the model outputs. Paid model calls go through the same budget
lock as visitor questions.
"""

from __future__ import annotations

import sqlite3
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from meeting_copilot.config import Settings
from meeting_copilot.demo import cache
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.store import SUPPORTED_SUFFIXES, import_transcript, ingest_document
from meeting_copilot.rag.answer import ask
from meeting_copilot.rag.llm import LLMError, LLMProvider, Usage, estimate_tokens
from meeting_copilot.rag.summary import (
    SUMMARY_MAX_OUTPUT_TOKENS,
    MeetingSummary,
    SummaryBudgetError,
    summarize_meeting,
    summarize_segments,
)
from meeting_copilot.rag.usage import Price, cost_usd
from meeting_copilot.transcripts import StoredSegment, load_segments
from meeting_copilot.workspace import SHARED

EXAMPLES_FILE = "demo_questions.toml"
# The demo archive's meetings are short (about 160-240 words), shorter than a live call's
# refresh step (live.ROLLING_MIN_WORDS): a replay shows a summary every this many words, so
# a visitor still sees it grow mid-meeting. The cached summaries are keyed by these points.
REPLAY_CHECKPOINT_WORDS = 120


@dataclass
class SeedReport:
    meetings_imported: int = 0
    documents_added: int = 0
    summaries: int = 0
    replay_summaries: int = 0
    answers: int = 0
    errors: list[str] = field(default_factory=list)


def load_examples(corpus: Path) -> list[str]:
    data = tomllib.loads((corpus / EXAMPLES_FILE).read_text(encoding="utf-8"))
    questions = [q.strip() for q in data.get("questions", []) if q.strip()]
    if not questions:
        raise ValueError(f"{corpus / EXAMPLES_FILE}: no questions")
    return questions


def import_corpus(
    conn: sqlite3.Connection, embedder: Embedder, corpus: Path, *, max_bytes: int
) -> tuple[int, int]:
    """Meetings and documents of the corpus into the shared archive; existing ones are
    skipped (meetings by file name, documents by content). Returns (meetings, documents)."""
    known = {
        r[0]
        for r in conn.execute("SELECT source_name FROM meetings WHERE workspace = ?", (SHARED,))
    }
    meetings = 0
    for path in sorted((corpus / "meetings").glob("*.md")):
        if path.name not in known:
            import_transcript(conn, embedder, path, max_bytes=max_bytes, workspace=SHARED)
            meetings += 1
    documents = 0
    for path in sorted((corpus / "docs").iterdir()):
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            result = ingest_document(conn, embedder, path, max_bytes=max_bytes, workspace=SHARED)
            documents += result.created
    return meetings, documents


def replay_checkpoints(segments: list[StoredSegment]) -> list[int]:
    """After which utterance a demo replay shows a new summary: every time
    REPLAY_CHECKPOINT_WORDS new words have been spoken, and once more at the end."""
    points, words, last = [], 0, 0
    for i, seg in enumerate(segments, start=1):
        words += len(seg.text.split())
        if words - last >= REPLAY_CHECKPOINT_WORDS or (i == len(segments) and words > last):
            points.append(i)
            last = words
    return points


@dataclass(frozen=True)
class SeedPlan:
    summaries: list[int]  # meeting ids still without a summary
    replays: dict[int, list[int]]  # meeting id -> checkpoints still to compute
    questions: list[str]  # example questions still without a cached answer

    @property
    def calls(self) -> int:
        return len(self.summaries) + sum(map(len, self.replays.values())) + len(self.questions)

    def worst_case_usd(self, price: Price | None, model: str) -> float | None:
        """Upper bound: every call with a long prompt and the longest allowed output."""
        if price is None:
            return None
        per_call = cost_usd(
            Usage(estimate_tokens("x" * 24_000), SUMMARY_MAX_OUTPUT_TOKENS), price, model
        )
        return round(per_call * self.calls, 4) if per_call is not None else None


def plan_seed(conn: sqlite3.Connection, questions: list[str], *, refresh: bool = False) -> SeedPlan:
    ids = [r[0] for r in conn.execute("SELECT id FROM meetings WHERE workspace = ?", (SHARED,))]
    summarized = {r[0] for r in conn.execute("SELECT meeting_id FROM meeting_summaries")}
    replayed = {r[0] for r in conn.execute("SELECT DISTINCT meeting_id FROM replay_summaries")}
    answered = {r[0] for r in conn.execute("SELECT question_key FROM demo_answers")}
    return SeedPlan(
        summaries=[m for m in ids if refresh or m not in summarized],
        replays={
            m: replay_checkpoints(load_segments(conn, m))
            for m in ids
            if refresh or m not in replayed
        },
        questions=[q for q in questions if refresh or cache.question_key(q) not in answered],
    )


def run_seed(
    conn: sqlite3.Connection,
    embedder: Embedder,
    llm: LLMProvider,
    settings: Settings,
    plan: SeedPlan,
    questions: list[str],
    *,
    progress: Callable[[str], None] = lambda _: None,
) -> SeedReport:
    report = SeedReport()
    keys = [cache.question_key(q) for q in questions]
    with conn:  # examples removed from the file must not stay on the demo's buttons
        conn.execute(
            f"DELETE FROM demo_answers WHERE question_key NOT IN ({','.join('?' * len(keys))})",  # noqa: S608
            keys,
        )
    for mid in plan.summaries:
        try:
            summarize_meeting(conn, llm, mid, settings)
            report.summaries += 1
            progress(f"summary of meeting #{mid}")
        except (LLMError, SummaryBudgetError) as exc:
            report.errors.append(f"summary of meeting #{mid}: {exc}")

    for mid, checkpoints in plan.replays.items():
        title = conn.execute("SELECT title FROM meetings WHERE id = ?", (mid,)).fetchone()[0]
        segments = load_segments(conn, mid)
        done: dict[int, MeetingSummary] = {}
        previous = None
        try:
            for upto in checkpoints:
                summary = summarize_segments(
                    conn, llm, segments[:upto], settings, title=title, previous=previous
                )
                if summary.points:
                    done[upto], previous = summary, summary
        except (LLMError, SummaryBudgetError) as exc:
            report.errors.append(f"replay summaries of meeting #{mid}: {exc}")
            continue  # a partial set would show a stale summary at the end: store none
        cache.store_replay_summaries(conn, mid, done)
        report.replay_summaries += len(done)
        progress(f"replay summaries of meeting #{mid}: {len(done)}")

    position = {cache.question_key(q): i for i, q in enumerate(questions)}
    for question in plan.questions:
        events = list(ask(conn, embedder, llm, question, settings, workspaces=(SHARED,)))
        failed = next((e for e in events if e.type == "error"), None)
        answer = next((e for e in events if e.type == "answer"), None)
        if failed or answer is None:
            report.errors.append(f"{question}: {failed.data['message'] if failed else 'no answer'}")
            continue
        if answer.data.get("reason") == "budget_exhausted":
            report.errors.append(f"{question}: daily budget exhausted")
            continue
        cache.store_answer(conn, question, position[cache.question_key(question)], events)
        report.answers += 1
        progress(f"answer: {question}")
    return report
