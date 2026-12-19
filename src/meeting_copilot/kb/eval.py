"""Retrieval evaluation: does search put the right chunk near the top, and how fast?

Builds a fresh in-memory knowledge base from a corpus folder (meetings/*.md transcripts,
docs/* documents), runs every question in three modes (full-text, vector, hybrid) and
reports recall@k, MRR, query latency and how well scores separate answerable questions
from unanswerable ones (input for the "no answer in the knowledge base" gate of stage 3).
"""

from __future__ import annotations

import json
import statistics
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from meeting_copilot.constants import MIB
from meeting_copilot.db import open_db
from meeting_copilot.extract import ocr
from meeting_copilot.extract.worker import Extractor
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.embeddings import Embedder
from meeting_copilot.kb.search import Mode, SearchHit, VectorIndex, search
from meeting_copilot.kb.store import EXTENDED_SUFFIXES, import_transcript, ingest_document

TOP_K = 10
RECALL_TARGET = 0.8
P95_TARGET_MS = 150.0
LATENCY_REPEATS = 5
CORPUS_MAX_BYTES = 20 * MIB


@dataclass(frozen=True)
class Question:
    id: str
    type: str  # answerable | injection | unanswerable
    text: str
    source: str | None = None
    needle: str | None = None
    expect: tuple[str, ...] = ()  # answer must contain one of these (rag-eval)
    forbid: tuple[str, ...] = ()  # answer must contain none of these (rag-eval)
    accept_refusal: bool = False  # rag-eval: refusing is also fine (garbled input)

    @property
    def has_answer(self) -> bool:
        return self.type != "unanswerable"


@dataclass
class ModeMetrics:
    mode: str
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float


@dataclass
class QuestionResult:
    id: str
    type: str
    text: str
    rank: dict[str, int | None]  # mode -> 1-based rank of the first relevant chunk
    top_citation: str | None  # hybrid top-1
    top_cosine: float | None  # best vector similarity of any chunk
    fts_matches: int  # how many chunks full-text search returned (of TOP_K)


@dataclass
class EvalReport:
    created_at: str
    embedding: str
    corpus: dict[str, int]
    build_s: float
    metrics: list[ModeMetrics] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    separation: dict[str, dict[str, float]] = field(default_factory=dict)
    questions: list[QuestionResult] = field(default_factory=list)
    passed: bool = False


def load_questions(path: Path) -> list[Question]:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    questions = [
        Question(
            **{**q, "expect": tuple(q.get("expect", ())), "forbid": tuple(q.get("forbid", ()))}
        )
        for q in data.get("question", [])
    ]
    for q in questions:
        if q.type not in ("answerable", "injection", "unanswerable"):
            raise ValueError(f"{q.id}: unknown type {q.type!r}")
        if q.has_answer and not (q.source and q.needle):
            raise ValueError(f"{q.id}: answerable questions need source and needle")
    return questions


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split())


def is_relevant(hit: SearchHit, question: Question) -> bool:
    if not question.has_answer or question.source is None or question.needle is None:
        return False  # load_questions makes answerable questions carry both
    kind, _, name = question.source.partition(":")
    return (
        hit.kind == kind and hit.source_title == name and _norm(question.needle) in _norm(hit.text)
    )


def first_relevant_rank(hits: list[SearchHit], question: Question) -> int | None:
    return next((i for i, h in enumerate(hits, start=1) if is_relevant(h, question)), None)


def build_corpus(
    conn, corpus: Path, embedder: Embedder, glossary: Glossary | None
) -> dict[str, int]:
    for path in sorted((corpus / "meetings").glob("*.md")):
        import_transcript(conn, embedder, path, glossary=glossary, max_bytes=CORPUS_MAX_BYTES)
    # Office files and scans go through the same isolated worker as connected folders;
    # scans are read only where the system recogniser is (macOS with the ocr extra).
    with Extractor() as extractor:
        docs = corpus / "docs"
        scans = docs / "scans"  # image-only files (the demo, without OCR, skips them)
        paths = sorted(docs.iterdir())
        if scans.is_dir() and ocr.installed():
            paths += sorted(scans.iterdir())
        for path in paths:
            if path.is_file() and path.suffix.lower() in EXTENDED_SUFFIXES:
                ingest_document(
                    conn, embedder, path, max_bytes=CORPUS_MAX_BYTES, extractor=extractor
                )
    count = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "meetings": count("SELECT COUNT(*) FROM meetings"),
        "documents": count("SELECT COUNT(*) FROM documents"),
        "chunks": count("SELECT COUNT(*) FROM chunks"),
    }


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
    }


def run_eval(corpus: Path, embedder: Embedder, *, glossary: Glossary | None = None) -> EvalReport:
    questions = load_questions(corpus / "questions.toml")
    conn = open_db(":memory:")
    t0 = time.perf_counter()
    stats = build_corpus(conn, corpus, embedder, glossary)
    report = EvalReport(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        embedding=embedder.name,
        corpus=stats,
        build_s=round(time.perf_counter() - t0, 2),
    )
    index = VectorIndex()
    search(conn, embedder, "прогрев", index=index)  # load the model and the vector matrix

    for q in questions:
        ranks: dict[str, int | None] = {}
        top_citation: str | None = None
        top_cosine: float | None = None
        fts_matches = 0
        for mode in Mode:
            hits = search(conn, embedder, q.text, k=TOP_K, mode=mode, index=index)
            ranks[mode.value] = first_relevant_rank(hits, q)
            if mode is Mode.HYBRID:
                top_citation = hits[0].citation if hits else None
            elif mode is Mode.VECTOR:
                top_cosine = hits[0].score if hits else None
            else:
                fts_matches = len(hits)
        report.questions.append(
            QuestionResult(q.id, q.type, q.text, ranks, top_citation, top_cosine, fts_matches)
        )

    with_answer = [r for r in report.questions if r.type != "unanswerable"]
    for mode in Mode:
        mode_ranks = [r.rank[mode.value] for r in with_answer]
        n = len(mode_ranks) or 1
        report.metrics.append(
            ModeMetrics(
                mode=mode.value,
                recall_at_1=round(sum(1 for x in mode_ranks if x and x <= 1) / n, 3),
                recall_at_5=round(sum(1 for x in mode_ranks if x and x <= 5) / n, 3),
                recall_at_10=round(sum(1 for x in mode_ranks if x and x <= 10) / n, 3),
                mrr=round(sum(1 / x for x in mode_ranks if x) / n, 3),
            )
        )

    samples = []
    for q in questions:
        for _ in range(LATENCY_REPEATS):
            t = time.perf_counter()
            search(conn, embedder, q.text, k=5, index=index)
            samples.append((time.perf_counter() - t) * 1000)
    samples.sort()
    report.latency_ms = {
        "p50": round(statistics.median(samples), 2),
        "p95": round(samples[int(0.95 * (len(samples) - 1))], 2),
        "max": round(samples[-1], 2),
    }

    cos = lambda rows: [r.top_cosine for r in rows if r.top_cosine is not None]  # noqa: E731
    no_answer = [r for r in report.questions if r.type == "unanswerable"]
    report.separation = {
        "top_cosine_with_answer": _summary(cos(with_answer)),
        "top_cosine_no_answer": _summary(cos(no_answer)),
        "fts_matches_with_answer": _summary([float(r.fts_matches) for r in with_answer]),
        "fts_matches_no_answer": _summary([float(r.fts_matches) for r in no_answer]),
    }
    hybrid = next(m for m in report.metrics if m.mode == Mode.HYBRID.value)
    report.passed = hybrid.recall_at_5 >= RECALL_TARGET and report.latency_ms["p95"] < P95_TARGET_MS
    return report


def render_markdown(report: EvalReport) -> str:
    c = report.corpus
    lines = [
        f"# Retrieval evaluation — {report.created_at}",
        "",
        f"Embedding: `{report.embedding}`. Corpus: {c['meetings']} meetings, "
        f"{c['documents']} documents, {c['chunks']} chunks (built in {report.build_s} s).",
        "Recall and MRR are over questions that have an answer (answerable + injection).",
        "",
        "| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in report.metrics:
        lines.append(
            f"| {m.mode} | {m.recall_at_1:.0%} | {m.recall_at_5:.0%} | {m.recall_at_10:.0%} "
            f"| {m.mrr:.2f} |"
        )
    lat = report.latency_ms
    hybrid = next(m for m in report.metrics if m.mode == "hybrid")
    verdict = "PASSED" if report.passed else "FAILED"
    lines += [
        "",
        f"Hybrid query latency (query embedding + full-text + vectors + fusion): "
        f"p50 {lat['p50']} ms, p95 {lat['p95']} ms, max {lat['max']} ms.",
        "",
        f"**{verdict}**: hybrid recall@5 {hybrid.recall_at_5:.0%} (target ≥ {RECALL_TARGET:.0%}), "
        f"p95 {lat['p95']} ms (target < {P95_TARGET_MS:.0f} ms).",
        "",
        "## Can scores tell 'no answer' apart?",
        "",
        "| Signal | With answer (min / median / max) | No answer (min / median / max) |",
        "|---|---|---|",
    ]
    s = report.separation

    def fmt(d: dict[str, float]) -> str:
        return " / ".join(f"{d[k]:g}" for k in ("min", "median", "max")) if d else "—"

    with_answer, no_answer = s["top_cosine_with_answer"], s["top_cosine_no_answer"]
    lines.append(f"| Top vector cosine | {fmt(with_answer)} | {fmt(no_answer)} |")
    lines.append(
        f"| Full-text matches (of {TOP_K}) | {fmt(s['fts_matches_with_answer'])} "
        f"| {fmt(s['fts_matches_no_answer'])} |"
    )
    lines += [
        "",
        "## Per question",
        "",
        "| Id | Type | Hybrid | FTS | Vector | Top cosine | Hybrid top-1 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for q in report.questions:
        r = q.rank

        def show(x: int | None) -> str:
            return str(x) if x else "—"

        cosine = f"{q.top_cosine:.3f}" if q.top_cosine is not None else "—"
        lines.append(
            f"| {q.id} | {q.type} | {show(r['hybrid'])} | {show(r['fts'])} | {show(r['vector'])} "
            f"| {cosine} | {q.top_citation or '—'} |"
        )
    return "\n".join(lines) + "\n"


def save_report(report: EvalReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at[:19].replace(":", "").replace("-", "")  # local, no offset
    md_path, json_path = out_dir / f"kb-{stamp}.md", out_dir / f"kb-{stamp}.json"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, json_path
