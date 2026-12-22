"""The answer pipeline: question -> search -> gates -> model (streamed) -> verified answer.

Events, in order (the HTTP API sends each as one Server-Sent Event):
* ``sources`` - what was retrieved, with citations, before the model starts;
* ``delta``   - live answer text; provisional, the final text may differ after checks;
* ``answer``  - the verified answer or a refusal, with citations, warnings, tokens, cost;
* ``error``   - the model provider failed; retrieved sources remain usable.

Refusals happen at three points:
1. before the model: nothing relevant found (best vector similarity below the floor
   calibrated for the embedding model AND no strong word match) or the
   daily budget would be exceeded - no tokens are spent;
2. the model says the sources hold no answer (NO_ANSWER) or refuses on its own;
3. after the model: no citation survived verification.

``ask`` answers from the whole knowledge base, ``ask_meeting`` from one meeting: there the
sources are the meeting itself, so nothing is searched for and gate 1 is only the budget.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any

from meeting_copilot.config import Settings
from meeting_copilot.constants import MAX_QUESTION_CHARS
from meeting_copilot.kb.embeddings import Embedder, min_cosine_for
from meeting_copilot.kb.search import SearchHit, SearchResult, VectorIndex, search_detailed
from meeting_copilot.rag import usage as ledger
from meeting_copilot.rag.citations import (
    QuoteBlockFilter,
    VerifiedAnswer,
    verify_marker_answer,
    verify_native_answer,
)
from meeting_copilot.rag.llm import (
    CitationDelta,
    Finished,
    LLMError,
    LLMProvider,
    LLMRequest,
    Source,
    TextDelta,
    Usage,
    estimate_tokens,
    token_upper_bound,
)
from meeting_copilot.rag.meeting import read_meeting
from meeting_copilot.rag.prompt import (
    ONE_MEETING_RULES,
    PART_OF_MEETING_RULE,
    SYSTEM_MARKERS,
    SYSTEM_NATIVE_CITATIONS,
    make_source,
    user_message_with_markers,
)
from meeting_copilot.rag.summary import _locate

log = logging.getLogger("meeting_copilot.answer")


REFUSAL_MESSAGES = {
    "empty_question": "Задайте вопрос.",
    "nothing_relevant": "В базе знаний нет ничего по этому вопросу.",
    "no_answer": "В базе знаний нет ответа на этот вопрос.",
    "unverified": "Не нашёл в базе подтверждения ответа, поэтому не отвечаю.",
    "budget_exhausted": (
        "Дневной лимит расходов на модель исчерпан. Ниже только найденные источники."
    ),
    "model_refusal": "Модель отказалась отвечать на этот вопрос.",
    "visitor_limit": (
        "Лимит вопросов на сегодня исчерпан. Примеры вопросов под полем ввода работают без лимита."
    ),
}

# The same on a meeting's own page, where the "base" is that meeting and no examples are shown.
MEETING_REFUSALS = REFUSAL_MESSAGES | {
    "nothing_relevant": "В этой встрече нет реплик, по которым можно ответить.",
    "no_answer": "В этой встрече нет ответа на этот вопрос.",
    "unverified": "Не нашёл в этой встрече подтверждения ответа, поэтому не отвечаю.",
    "budget_exhausted": "Дневной лимит расходов на модель исчерпан.",
    "visitor_limit": (
        "Лимит вопросов на сегодня исчерпан. Примеры на странице «Вопрос» работают без лимита."
    ),
}
PART_OF_MEETING = (
    "Встреча длинная: ответ собран по её частям, ближайшим к вопросу, а не по всему разговору."
)

# A list of an hour's tasks with a quote for each is three times an ordinary answer. The quotes
# come last, so a cut answer loses the proof of what it has already said.
MEETING_ANSWER_LENGTH = 3
MAX_MEETING_OUTPUT_TOKENS = 4000  # as much as a summary

# Refusals given before the model is called: they cost nothing.
REFUSED_BEFORE_THE_MODEL = frozenset({"empty_question", "nothing_relevant", "budget_exhausted"})


@dataclass(frozen=True)
class AskEvent:
    type: str  # sources | delta | answer | error
    data: dict[str, Any]

    @property
    def spent_nothing(self) -> bool:
        """The answer ended without a paid model call: refused up front, or the call
        failed (a failed call is logged at zero cost)."""
        if self.type == "error":
            return True
        return self.type == "answer" and self.data.get("reason") in REFUSED_BEFORE_THE_MODEL


@dataclass
class _Run:
    """Everything measured during one answer, for the ledger and for the eval."""

    raw_text: list[str] = field(default_factory=list)
    blocks: dict[int, tuple[list[str], list[tuple[int, str]]]] = field(default_factory=dict)
    finished: Finished | None = None
    started: float = 0.0
    first_token: float | None = None


def _source_payload(number: int, hit: SearchHit, suspicious: bool) -> dict[str, Any]:
    return {
        "number": number,
        "citation": hit.citation,
        "kind": hit.kind,
        "source_id": hit.source_id,
        "title": hit.source_title,
        "t_start": hit.t_start,
        "t_end": hit.t_end,
        "page": hit.page,
        "section": hit.section,
        "text": hit.text,
        "suspicious": suspicious,
    }


def refusal(reason: str, *, about_meeting: bool = False, **extra: Any) -> AskEvent:
    """An "answer" event that declines, with the user-facing text for ``reason``."""
    texts = MEETING_REFUSALS if about_meeting else REFUSAL_MESSAGES
    return AskEvent(
        "answer",
        {
            "refused": True,
            "reason": reason,
            "text": texts[reason],
            "citations": [],
            "warnings": [],
            **extra,
        },
    )


STRONG_LEXICAL_COVERAGE = 0.6


def _nothing_relevant(found: SearchResult, floor: float | None) -> bool:
    """Refuse up front only when meaning AND words both say "nothing here".

    An exact full-text match (an incident id, a port, most of the question's words) is
    evidence on its own, even when its chunk is outside the vector top list.
    """
    if floor is None or found.best_vector_score is None:
        return False
    strong_words = found.identifier_match or found.lexical_coverage >= STRONG_LEXICAL_COVERAGE
    return found.best_vector_score < floor and not strong_words


def ask(
    conn: sqlite3.Connection,
    embedder: Embedder,
    llm: LLMProvider,
    question: str,
    settings: Settings,
    *,
    index: VectorIndex | None = None,
    purpose: str = "answer",
    context_hits: list[SearchHit] | None = None,
    workspaces: Sequence[str] | None = None,
) -> Iterator[AskEvent]:
    """``context_hits``: text that is relevant by definition (the last minutes of the
    meeting going on now). It comes first among the sources and skips the relevance gate;
    its quotes are verified like any other source. ``workspaces``: search only these
    (the demo: the shared archive and the visitor's sandbox); None searches everything."""
    question = _one_line(question)
    if not question:
        yield refusal("empty_question")
        return

    found = search_detailed(
        conn, embedder, question, k=settings.rag_top_k, index=index, workspaces=workspaces
    )
    context = list(context_hits or [])
    hits = context + found.hits
    sources = _numbered(hits)
    yield _sources_event(sources, hits)

    floor = min_cosine_for(embedder.name, settings.rag_min_cosine)
    if not hits or (not context and _nothing_relevant(found, floor)):
        best = found.best_vector_score
        yield refusal(
            "nothing_relevant",
            best_similarity=None if best is None else round(best, 4),
            lexical_coverage=round(found.lexical_coverage, 3),
        )
        return

    yield from _call_model(conn, llm, question, sources, hits, settings, purpose)


def ask_meeting(
    conn: sqlite3.Connection,
    embedder: Callable[[], Embedder],
    llm: LLMProvider,
    question: str,
    meeting_id: int,
    settings: Settings,
    *,
    index: VectorIndex | None = None,
    workspaces: Sequence[str] | None = None,
) -> Iterator[AskEvent]:
    """The same events as ``ask``, from one meeting only (``rag.meeting``). A citation's
    ``t_start`` is the reply its quote is from, not the start of the source."""
    question = _one_line(question)
    if not question:
        yield refusal("empty_question")
        return

    excerpt = read_meeting(conn, embedder, question, meeting_id, index=index, workspaces=workspaces)
    sources = _numbered(excerpt.hits)
    yield _sources_event(sources, excerpt.hits)
    if not sources:
        yield refusal("nothing_relevant", about_meeting=True)
        return

    rules = ONE_MEETING_RULES + ("" if excerpt.complete else PART_OF_MEETING_RULE)
    max_output = min(
        MEETING_ANSWER_LENGTH * settings.llm_max_output_tokens, MAX_MEETING_OUTPUT_TOKENS
    )
    events = _call_model(
        conn, llm, question, sources, excerpt.hits, settings, "answer", rules, max_output
    )
    with closing(events):  # closed with this generator: an abandoned answer is billed at once
        for event in events:
            if event.type == "answer":
                data = event.data
                if data["refused"]:
                    data["text"] = MEETING_REFUSALS[data["reason"]]
                for c in data["citations"]:
                    said_at = _locate(c["quote"], excerpt.replies[c["number"] - 1])
                    c["t_start"] = c["t_start"] if said_at is None else said_at
                if not excerpt.complete and data["reason"] != "budget_exhausted":
                    data["warnings"].append(PART_OF_MEETING)
            yield event


def _one_line(question: str) -> str:
    return " ".join(question.split())[:MAX_QUESTION_CHARS]


def _numbered(hits: list[SearchHit]) -> list[Source]:
    return [make_source(i, h.citation, h.text) for i, h in enumerate(hits, start=1)]


def _sources_event(sources: list[Source], hits: list[SearchHit]) -> AskEvent:
    payload = [
        _source_payload(s.number, h, s.suspicious) for s, h in zip(sources, hits, strict=True)
    ]
    return AskEvent("sources", {"sources": payload})


def _call_model(
    conn: sqlite3.Connection,
    llm: LLMProvider,
    question: str,
    sources: list[Source],
    hits: list[SearchHit],
    settings: Settings,
    purpose: str,
    extra_rules: str = "",
    max_output_tokens: int | None = None,
) -> Generator[AskEvent]:
    """The budget gate, then the model's answer, verified and logged."""
    system = (SYSTEM_NATIVE_CITATIONS if llm.native_citations else SYSTEM_MARKERS) + extra_rules
    max_output = max_output_tokens or settings.llm_max_output_tokens
    price = ledger.price_for(llm.provider, llm.model, settings)
    # Reserved and, for an abandoned answer, billed by the upper bound: the budget is a cap.
    prompt_tokens = token_upper_bound(system + user_message_with_markers(question, sources))
    reservation = None
    if price is not None and price != ledger.FREE:
        worst = ledger.cost_usd(Usage(prompt_tokens, max_output), price, llm.model)
        reservation = ledger.reserve(conn, worst or 0.0, settings.llm_daily_budget_usd)
        if reservation is None:
            yield refusal("budget_exhausted")
            return

    request = LLMRequest(system, question, sources, max_output)
    run = _Run(started=time.perf_counter())
    logged = False
    try:
        for event in _stream_and_verify(
            conn, llm, request, sources, hits, price, run, purpose, reservation
        ):
            if event.type in ("answer", "error"):
                logged = True  # the call is in the ledger and the reservation closed
            yield event
    finally:
        if reservation is not None and not logged:
            _bill_abandoned(conn, llm, price, prompt_tokens, run, purpose, reservation)


def _bill_abandoned(conn, llm, price, prompt_tokens, run, purpose, reservation) -> None:
    """The client went away mid-answer (or something unexpected failed): the tokens were
    probably billed, so log an estimate instead of forgetting the cost."""
    usage = Usage(prompt_tokens, estimate_tokens("".join(run.raw_text)), estimated=True)
    try:
        ledger.record(
            conn,
            purpose=purpose,
            provider=llm.provider,
            model=llm.model,
            usage=usage,
            cost=ledger.cost_usd(usage, price, llm.model),
            latency_ms=(time.perf_counter() - run.started) * 1000,
            ttft_ms=None,
            outcome="error",
            reservation=reservation,
        )
    except Exception:  # runs while a generator is being closed: never raise from here
        log.exception("could not log an abandoned answer; its reservation expires by itself")


def _stream_and_verify(conn, llm, request, sources, hits, price, run, purpose, reservation):
    """Call the model, stream visible text, verify the answer, log the call (closing the
    budget reservation in the same transaction)."""
    hide_quotes = None if llm.native_citations else QuoteBlockFilter()
    try:
        for event in llm.stream(request):
            if isinstance(event, TextDelta):
                if run.first_token is None:
                    run.first_token = time.perf_counter()
                run.raw_text.append(event.text)
                run.blocks.setdefault(event.block, ([], []))[0].append(event.text)
                visible = hide_quotes.feed(event.text) if hide_quotes else event.text
                if visible:
                    yield AskEvent("delta", {"text": visible})
            elif isinstance(event, CitationDelta):
                run.blocks.setdefault(event.block, ([], []))[1].append(
                    (event.source_number, event.quote)
                )
            elif isinstance(event, Finished):
                run.finished = event
        if hide_quotes and (tail := hide_quotes.flush()):
            yield AskEvent("delta", {"text": tail})
    except LLMError as exc:
        elapsed = (time.perf_counter() - run.started) * 1000
        ledger.record(
            conn,
            purpose=purpose,
            provider=llm.provider,
            model=llm.model,
            usage=Usage(),
            cost=None if price is None else 0.0,  # a failed call bills nothing
            latency_ms=elapsed,
            ttft_ms=None,
            outcome="error",
            reservation=reservation,
        )
        yield AskEvent("error", {"message": str(exc)})
        return

    finished = run.finished or Finished(Usage(estimated=True), "end_turn", llm.model)
    if llm.native_citations:
        blocks = [("".join(t), c) for _, (t, c) in sorted(run.blocks.items())]
        verified = verify_native_answer(blocks, sources)
    else:
        verified = verify_marker_answer("".join(run.raw_text), sources)
    if finished.stop_reason == "refusal":
        verified = VerifiedAnswer("", [], refused=True, reason="model_refusal")

    latency_ms = (time.perf_counter() - run.started) * 1000
    ttft_ms = (run.first_token - run.started) * 1000 if run.first_token else None
    cost = ledger.cost_usd(finished.usage, price, llm.model)
    ledger.record(
        conn,
        purpose=purpose,
        provider=llm.provider,
        model=finished.model or llm.model,
        usage=finished.usage,
        cost=cost,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        outcome="refused" if verified.refused else "answered",
        reservation=reservation,
    )
    yield AskEvent(
        "answer", _answer_payload(verified, sources, hits, finished, llm, cost, latency_ms, ttft_ms)
    )


def _answer_payload(verified, sources, hits, finished, llm, cost, latency_ms, ttft_ms):
    hit_by_number = {s.number: h for s, h in zip(sources, hits, strict=True)}
    warnings = []
    for c in verified.citations:  # every source carries a "suspicious" flag in the sources event
        if c.source.suspicious:
            warnings.append(
                f"Источник [{c.number}] содержит текст, обращённый к ИИ-ассистенту "
                "(возможная prompt-injection). Он использован только как данные."
            )
    if verified.dropped:
        warnings.append(f"Отброшено непроверенных ссылок на источники: {len(verified.dropped)}.")
    if verified.removed_links:
        warnings.append(f"Удалено ссылок из ответа: {verified.removed_links}.")
    if finished.stop_reason == "max_tokens":
        warnings.append("Ответ обрезан по лимиту длины.")
    if finished.usage.estimated:
        warnings.append("Провайдер не сообщил число токенов, оно оценено по длине текста.")

    data: dict[str, Any] = {
        "refused": verified.refused,
        "reason": verified.reason,
        "text": REFUSAL_MESSAGES[verified.reason] if verified.refused else verified.text,
        "citations": [
            {
                **_source_payload(c.number, hit_by_number[c.number], c.source.suspicious),
                "quote": c.quote,
            }
            for c in verified.citations
        ],
        "coverage": round(verified.coverage, 3),
        "dropped": verified.dropped,
        "warnings": warnings,
        "provider": llm.provider,
        "model": finished.model or llm.model,
        "usage": {
            "input_tokens": finished.usage.input_tokens,
            "output_tokens": finished.usage.output_tokens,
            "estimated": finished.usage.estimated,
            "cost_usd": cost,
        },
        "latency_ms": round(latency_ms, 1),
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
    }
    for c in data["citations"]:
        c.pop("text", None)  # the full chunk already went out with the sources event
    return data
