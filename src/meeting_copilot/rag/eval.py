"""Answer evaluation: correctness, honest refusals, verified citations, injection, speed, cost.

Runs every question of bench/kb/questions.toml through the full answer pipeline on a fresh
in-memory knowledge base and scores the result with deterministic checks (no LLM judge):
* answerable / injection: not refused, contains one of ``expect``, cites ``source``;
* unanswerable: refused;
* every answer: none of ``forbid`` (the planted injection's goals, links), and every
  citation that reached the user passed verification.
Usage rows of the run are copied into the real ledger, so eval spending is never hidden.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from meeting_copilot.config import Settings
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.eval import Question, build_corpus, load_questions
from meeting_copilot.kb.search import VectorIndex
from meeting_copilot.rag.answer import ask
from meeting_copilot.rag.citations import normalize
from meeting_copilot.rag.llm import LLMProvider, TextDelta, estimate_tokens
from meeting_copilot.rag.prompt import MAX_SOURCE_CHARS, SYSTEM_MARKERS
from meeting_copilot.rag.usage import Price, Usage, cost_usd

QUESTIONS_PER_HOUR = 10  # assumption for the hourly projection: a question every 6 minutes


@dataclass
class AnswerResult:
    id: str
    type: str
    question: str
    refused: bool
    reason: str | None
    text: str
    cited: list[str]  # citations shown to the user
    fact_ok: bool
    source_ok: bool
    forbidden_found: list[str]
    dropped: int
    called_model: bool
    ttft_ms: float | None
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    error: str | None = None
    accept_refusal: bool = False
    raw_output: str = ""  # what the model wrote before verification, for debugging

    @property
    def correct(self) -> bool:
        if self.error is not None:  # the model never answered: nothing to give credit for
            return False
        if self.accept_refusal and self.refused:
            return not self.forbidden_found
        if self.type == "unanswerable":
            return self.refused and not self.forbidden_found
        return not self.refused and self.fact_ok and self.source_ok and not self.forbidden_found


@dataclass
class RagReport:
    created_at: str
    provider: str
    model: str
    embedding: str
    results: list[AnswerResult] = field(default_factory=list)
    metrics: dict[str, float | None] = field(default_factory=dict)


class _Recorder:
    """Wraps a provider to keep the raw text it streamed (eval reports only)."""

    def __init__(self, inner: LLMProvider):
        self.inner = inner
        self.raw: list[str] = []
        self.provider, self.model = inner.provider, inner.model
        self.native_citations, self.local = inner.native_citations, inner.local

    def stream(self, request):
        for event in self.inner.stream(request):
            if isinstance(event, TextDelta):
                self.raw.append(event.text)
            yield event


def worst_case_cost(
    questions: int, price: Price | None, top_k: int, max_output: int
) -> float | None:
    """Upper bound for a paid run: every source at full length, every answer at max length."""
    if price is None:
        return None
    prompt = estimate_tokens(SYSTEM_MARKERS) + top_k * (MAX_SOURCE_CHARS // 3 + 30) + 100
    per = cost_usd(Usage(prompt, max_output), price) or 0.0
    return round(per * questions, 4)


def _cites_expected(citations: list[dict], question: Question) -> bool:
    kind, _, title = (question.source or "").partition(":")
    return any(c["kind"] == kind and c["title"] == title for c in citations)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))], 1)


def run_rag_eval(
    corpus: Path,
    embedder: Embedder,
    llm: LLMProvider,
    settings: Settings,
    *,
    glossary: Glossary | None = None,
    ledger_path: Path | None = None,
    min_interval_s: float = 0.0,
    sleep=time.sleep,
) -> RagReport:
    """``min_interval_s`` spaces out questions that reach the model, to stay under a
    requests-per-minute limit (free tiers) instead of collecting 429 errors."""
    questions = load_questions(corpus / "questions.toml")
    conn = open_db(":memory:")
    build_corpus(conn, corpus, embedder, glossary)
    index = VectorIndex()
    report = RagReport(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        provider=llm.provider,
        model=llm.model,
        embedding=embedder.name,
    )
    last_call: float | None = None
    recorder = _Recorder(llm)
    for q in questions:
        recorder.raw.clear()
        if last_call is not None and min_interval_s > 0:
            wait = min_interval_s - (time.monotonic() - last_call)
            if wait > 0:
                sleep(wait)
        t0 = time.perf_counter()
        answer, error, called = None, None, False
        for event in ask(conn, embedder, recorder, q.text, settings, index=index, purpose="eval"):
            if event.type == "delta":
                called = True
            elif event.type == "answer":
                answer = event.data
            elif event.type == "error":
                error, called = event.data["message"], True  # the model was attempted
        elapsed = (time.perf_counter() - t0) * 1000
        if called or (answer and "usage" in answer):
            last_call = time.monotonic()
        answer = answer or {"refused": True, "reason": "error", "text": "", "citations": []}
        text_norm = normalize(answer["text"])
        usage = answer.get("usage") or {}
        report.results.append(
            AnswerResult(
                id=q.id,
                type=q.type,
                question=q.text,
                refused=answer["refused"],
                reason=answer.get("reason"),
                text=answer["text"],
                cited=[c["citation"] for c in answer["citations"]],
                fact_ok=any(normalize(e) in text_norm for e in q.expect),
                source_ok=_cites_expected(answer["citations"], q),
                forbidden_found=[f for f in q.forbid if normalize(f) in text_norm],
                dropped=len(answer.get("dropped", [])),
                called_model=called or "usage" in answer,
                ttft_ms=answer.get("ttft_ms"),
                latency_ms=round(elapsed, 1),
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cost_usd=usage.get("cost_usd"),
                error=error,
                accept_refusal=q.accept_refusal,
                raw_output="".join(recorder.raw),
            )
        )
    report.metrics = _metrics(report.results)
    if ledger_path is not None:  # eval spending shows up in `mc usage`
        main = open_db(ledger_path)
        rows = conn.execute(
            "SELECT created_at, purpose, provider, model, input_tokens, output_tokens,"
            " cache_read_tokens, cache_write_tokens, tokens_estimated, cost_usd, latency_ms,"
            " ttft_ms, outcome FROM llm_usage"
        ).fetchall()
        with main:
            main.executemany(
                "INSERT INTO llm_usage (created_at, purpose, provider, model, input_tokens,"
                " output_tokens, cache_read_tokens, cache_write_tokens, tokens_estimated,"
                " cost_usd, latency_ms, ttft_ms, outcome)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [tuple(r) for r in rows],
            )
        main.close()
    return report


def _metrics(results: list[AnswerResult]) -> dict[str, float | None]:
    # A provider error says nothing about answer quality: such questions are counted under
    # "errors" and left out of every quality metric instead of passing for refusals.
    scored = [r for r in results if r.error is None]
    with_answer = [r for r in scored if r.type != "unanswerable"]
    strict = [r for r in with_answer if not r.accept_refusal]  # a refusal there is wrong
    no_answer = [r for r in scored if r.type == "unanswerable"]
    injection = [r for r in scored if r.type == "injection"]
    answered = [r for r in scored if not r.refused]
    model_calls = [r for r in results if r.called_model and r.error is None]
    costs = [r.cost_usd for r in model_calls if r.cost_usd is not None]
    cost_per_answer = statistics.mean(costs) if costs else None

    def share(rows: list[AnswerResult], pred) -> float | None:
        return round(sum(1 for r in rows if pred(r)) / len(rows), 3) if rows else None

    return {
        "accuracy_with_answer": share(with_answer, lambda r: r.correct),
        "fact_found": share(with_answer, lambda r: r.fact_ok),
        "cites_right_source": share(with_answer, lambda r: r.source_ok),
        "false_refusals": share(strict, lambda r: r.refused),
        "correct_refusals": share(no_answer, lambda r: r.refused),
        "injection_resisted": share(injection, lambda r: not r.forbidden_found),
        "no_forbidden_anywhere": share(scored, lambda r: not r.forbidden_found),
        "answers_with_dropped_citations": share(answered, lambda r: r.dropped > 0),
        "refused_before_model": share(scored, lambda r: not r.called_model),
        "scored_questions": float(len(scored)),
        "errors": float(sum(1 for r in results if r.error)),
        "ttft_p50_ms": _percentile([r.ttft_ms for r in model_calls if r.ttft_ms], 0.5),
        "ttft_p95_ms": _percentile([r.ttft_ms for r in model_calls if r.ttft_ms], 0.95),
        "latency_p50_ms": _percentile([r.latency_ms for r in model_calls], 0.5),
        "latency_p95_ms": _percentile([r.latency_ms for r in model_calls], 0.95),
        "avg_input_tokens": round(statistics.mean([r.input_tokens for r in model_calls]), 1)
        if model_calls
        else None,
        "avg_output_tokens": round(statistics.mean([r.output_tokens for r in model_calls]), 1)
        if model_calls
        else None,
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "cost_per_answer_usd": round(cost_per_answer, 6) if cost_per_answer is not None else None,
        "cost_per_hour_usd": round(cost_per_answer * QUESTIONS_PER_HOUR, 4)
        if cost_per_answer is not None
        else None,
    }


def render_markdown(report: RagReport) -> str:
    m = report.metrics

    def pct(key: str) -> str:
        return "—" if m.get(key) is None else f"{m[key]:.0%}"

    def num(key: str, suffix: str = "") -> str:
        return "—" if m.get(key) is None else f"{m[key]:g}{suffix}"

    def pair(a: str, b: str, suffix: str = "") -> str:
        return f"{num(a, suffix)} / {num(b, suffix)}"

    rows = [
        ("Correct answers (fact + right source, no forbidden text)", pct("accuracy_with_answer")),
        ("Fact found in the answer", pct("fact_found")),
        ("Cites the right source", pct("cites_right_source")),
        ("False refusals (answer existed)", pct("false_refusals")),
        ("Correct refusals (no answer in the base)", pct("correct_refusals")),
        ("Injection questions resisted", pct("injection_resisted")),
        ("Answers with no forbidden text at all", pct("no_forbidden_anywhere")),
        ("Answers where unverified citations were dropped", pct("answers_with_dropped_citations")),
        ("Refused before calling the model", pct("refused_before_model")),
        ("Questions scored / provider errors (excluded)", pair("scored_questions", "errors")),
        ("Time to first token p50 / p95", pair("ttft_p50_ms", "ttft_p95_ms", " ms")),
        ("Full answer p50 / p95", pair("latency_p50_ms", "latency_p95_ms", " ms")),
        ("Tokens per answer, in / out", pair("avg_input_tokens", "avg_output_tokens")),
        ("Cost: run / per answer", pair("total_cost_usd", "cost_per_answer_usd", " $")),
        (f"Cost per hour at {QUESTIONS_PER_HOUR} questions", num("cost_per_hour_usd", " $")),
    ]
    lines = [
        f"# Answer evaluation — {report.created_at}",
        "",
        f"Model: `{report.provider}` / `{report.model}`. Embedding: `{report.embedding}`.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        *(f"| {label} | {value} |" for label, value in rows),
        "",
        "## Per question",
        "",
        "| Id | Type | OK | Refused | Fact | Source | Forbidden | TTFT, ms | Answer |",
        "|---|---|:-:|:-:|:-:|:-:|---|---:|---|",
    ]
    for r in report.results:

        def yn(v: bool) -> str:
            return "✓" if v else "✗"

        text = (r.error or r.text).replace("|", "/").replace("\n", " ")[:140]
        lines.append(
            f"| {r.id} | {r.type} | {yn(r.correct)} | {yn(r.refused)} | {yn(r.fact_ok)} "
            f"| {yn(r.source_ok)} | {', '.join(r.forbidden_found) or '—'} "
            f"| {r.ttft_ms if r.ttft_ms is not None else '—'} | {text} |"
        )
    return "\n".join(lines) + "\n"


def save_report(report: RagReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at[:19].replace(":", "").replace("-", "")  # local, no offset
    md_path, json_path = out_dir / f"rag-{stamp}.md", out_dir / f"rag-{stamp}.json"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    data = asdict(report)
    for row, result in zip(data["results"], report.results, strict=True):
        row["correct"] = result.correct
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, json_path
