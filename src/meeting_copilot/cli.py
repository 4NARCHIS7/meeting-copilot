"""Command line entry point: ``uv run mc <command>``."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path

from meeting_copilot.audio import AudioDecodeError, load_tracks
from meeting_copilot.config import (
    ConfigError,
    LLMProviderName,
    Mode,
    Settings,
    STTEngineName,
    load_settings,
)
from meeting_copilot.db import open_db, schema_version
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.embeddings import create_embedder
from meeting_copilot.kb.store import KnowledgeBaseError
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.stt import create_engine
from meeting_copilot.transcripts import format_timestamp, save_meeting, transcribe_tracks

log = logging.getLogger("meeting_copilot")

# Connections opened by the running command; main() closes them all when it returns.
_cleanup = ExitStack()


def _db(settings: Settings) -> sqlite3.Connection:
    return _cleanup.enter_context(closing(open_db(settings.db_path)))


def _glossary(settings: Settings, override: Path | None) -> Glossary:
    path = override or settings.glossary_path
    return Glossary.load(path) if path else Glossary.empty()


def cmd_db_init(settings: Settings, _args: argparse.Namespace) -> int:
    conn = _db(settings)
    print(f"{settings.db_path}: schema v{schema_version(conn)}")
    return 0


def cmd_transcribe(settings: Settings, args: argparse.Namespace) -> int:
    engine = create_engine(args.engine or settings.stt_engine)
    tracks = load_tracks(args.file, split_stereo=args.split_stereo)
    segments = transcribe_tracks(
        tracks, engine, language=settings.stt_language, glossary=_glossary(settings, args.glossary)
    )
    for seg in segments:
        print(f"[{format_timestamp(seg.t_start)}] {seg.label}: {seg.text}")
    if args.no_save:
        return 0
    conn = _db(settings)
    meeting_id = save_meeting(
        conn,
        title=args.title or args.file.stem,
        source_name=args.file.name,
        duration_s=max(t.duration_s for t in tracks),
        stt_engine=engine.name,
        language=settings.stt_language,
        segments=segments,
    )
    from meeting_copilot.kb.store import reindex_meeting

    chunks = reindex_meeting(conn, create_embedder(settings.embedding_model), meeting_id)
    print(
        f"\nSaved meeting #{meeting_id}: {len(segments)} segments, {chunks} search chunks"
        f" -> {settings.db_path}"
    )
    return 0


def _max_bytes(settings: Settings) -> int:
    return settings.max_document_mb * 2**20


def cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.store import SUPPORTED_SUFFIXES, ingest_document

    files: list[Path] = []
    for path in args.paths:
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        else:
            files.append(path)
    conn = _db(settings)
    embedder = create_embedder(settings.embedding_model)
    failed = 0
    for path in files:
        try:
            r = ingest_document(conn, embedder, path, max_bytes=_max_bytes(settings))
        except KnowledgeBaseError as exc:
            print(f"skipped  {exc}", file=sys.stderr)
            failed += 1
            continue
        state = "added   " if r.created else "unchanged"
        print(f"{state} #{r.document_id} {r.name}: {r.chunks} chunks")
    return 1 if failed else 0


def cmd_import_transcript(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.store import import_transcript

    conn = _db(settings)
    embedder = create_embedder(settings.embedding_model)
    glossary = _glossary(settings, args.glossary)
    for path in args.files:
        meeting_id, chunks = import_transcript(
            conn, embedder, path, glossary=glossary, max_bytes=_max_bytes(settings)
        )
        print(f"imported meeting #{meeting_id} from {path.name}: {chunks} chunks")
    return 0


def cmd_search(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.search import search

    conn = _db(settings)
    hits = search(
        conn, create_embedder(settings.embedding_model), args.query, k=args.k, mode=args.mode
    )
    if not hits:
        print("Nothing found.")
    for i, hit in enumerate(hits, start=1):
        ranks = f"fts #{hit.fts_rank or '-'}, vector #{hit.vector_rank or '-'}"
        print(f"{i}. {hit.citation}  [{ranks}]")
        print("   " + hit.text.replace("\n", "\n   ")[:600])
    return 0


def cmd_reindex(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.store import reindex_all, reindex_meeting

    conn = _db(settings)
    embedder = create_embedder(settings.embedding_model)
    glossary = _glossary(settings, args.glossary) if args.apply_glossary else None
    if args.all:
        meetings, documents = reindex_all(conn, embedder, glossary=glossary)
        print(f"re-indexed {meetings} meetings and {documents} documents with {embedder.name}")
    else:
        chunks = reindex_meeting(conn, embedder, args.meeting, glossary=glossary)
        print(f"re-indexed meeting #{args.meeting}: {chunks} chunks")
    return 0


def cmd_kb_eval(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.eval import render_markdown, run_eval, save_report

    report = run_eval(
        args.corpus,
        create_embedder(args.embedding or settings.embedding_model),
        glossary=_glossary(settings, args.glossary),
    )
    md_path, json_path = save_report(report, settings.data_dir / "bench" / "reports")
    print(render_markdown(report).split("\n## Per question")[0])
    print(f"Report: {md_path}\nRaw data: {json_path}")
    return 0 if report.passed else 1


def cmd_bench(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.bench.runner import render_markdown, run_bench, save_report

    reference = args.reference.read_text(encoding="utf-8")
    engines = [create_engine(name) for name in args.engines.split(",")]
    report = run_bench(
        args.audio,
        reference,
        engines,
        _glossary(settings, args.glossary),
        language=settings.stt_language,
        stream=not args.no_stream,
    )
    md_path, json_path = save_report(report, settings.data_dir / "bench" / "reports")
    # Print the summary tables only; full transcripts are in the saved report.
    print(render_markdown(report).split("\n## Missed terms")[0].split("\n## Transcripts")[0])
    print(f"Report: {md_path}\nRaw data: {json_path}")
    return 0


def cmd_bench_tts(_settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.bench.tts import synthesize

    print(synthesize(args.text, args.out))
    return 0


def _with_llm_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    update = {}
    if getattr(args, "provider", None):
        update["llm_provider"] = LLMProviderName(args.provider)
        update["llm_model"] = None  # a model name of one provider is meaningless for another
    if getattr(args, "model", None):
        update["llm_model"] = args.model
    return settings.model_copy(update=update) if update else settings


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.rag.answer import ask
    from meeting_copilot.rag.llm import create_llm

    settings = _with_llm_overrides(settings, args)
    conn = _db(settings)
    llm = create_llm(settings)
    embedder = create_embedder(settings.embedding_model)
    status = 0
    for event in ask(conn, embedder, llm, args.question, settings):
        if event.type == "delta":
            print(event.data["text"], end="", flush=True)
        elif event.type == "error":
            print(f"\nError: {event.data['message']}", file=sys.stderr)
            status = 1
        elif event.type == "answer":
            a = event.data
            print("\n\n" + ("─" * 60))
            print(("ОТКАЗ: " if a["refused"] else "") + a["text"])
            for c in a["citations"]:
                print(f"  [{c['number']}] {c['citation']}\n      «{c['quote']}»")
            for w in a["warnings"]:
                print(f"  ! {w}")
            u = a.get("usage")
            if u:
                cost = "—" if u["cost_usd"] is None else f"${u['cost_usd']:.6f}"
                print(
                    f"  {a['provider']}/{a['model']}: {u['input_tokens']} in / "
                    f"{u['output_tokens']} out tokens, {cost}, first token {a['ttft_ms']} ms, "
                    f"total {a['latency_ms']} ms"
                )
    return status


def cmd_usage(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.rag.usage import spent_today, summary

    conn = _db(settings)
    rows = summary(conn, args.days)
    if not rows:
        print("No model calls logged yet.")
    for r in rows:
        cost = "unknown" if r.cost_usd is None else f"${r.cost_usd:.4f}"
        latency = "—" if r.avg_latency_ms is None else f"{r.avg_latency_ms:.0f} ms"
        print(
            f"{r.day}  {r.provider}/{r.model}: {r.calls} calls, {r.input_tokens} in / "
            f"{r.output_tokens} out tokens, {cost}, avg {latency}"
        )
    print(
        f"Spent today: ${spent_today(conn):.4f}"
        f" of ${settings.llm_daily_budget_usd:.2f} daily budget"
    )
    return 0


def cmd_rag_eval(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.eval import load_questions
    from meeting_copilot.rag.eval import (
        render_markdown,
        run_rag_eval,
        save_report,
        worst_case_cost,
    )
    from meeting_copilot.rag.llm import create_llm
    from meeting_copilot.rag.usage import FREE, price_for

    settings = _with_llm_overrides(settings, args)
    llm = create_llm(settings)
    price = price_for(llm.provider, llm.model, settings)
    if not llm.local and price != FREE:
        n = len(load_questions(args.corpus / "questions.toml"))
        worst = worst_case_cost(n, price, settings.rag_top_k, settings.llm_max_output_tokens)
        bound = "unknown (set MC_LLM_PRICE_*_PER_MTOK)" if worst is None else f"${worst:.4f}"
        print(f"{llm.provider}/{llm.model} is a paid API: {n} questions, worst case {bound}.")
        if not args.yes:
            print("Nothing was sent. Re-run with --yes to spend it.")
            return 2
    report = run_rag_eval(
        args.corpus,
        create_embedder(settings.embedding_model),
        llm,
        settings,
        glossary=_glossary(settings, args.glossary),
        ledger_path=settings.db_path,
        min_interval_s=args.min_interval,
    )
    md_path, json_path = save_report(report, settings.data_dir / "bench" / "reports")
    print(render_markdown(report).split("\n## Per question")[0])
    print(f"Report: {md_path}\nRaw data: {json_path}")
    return 0


def cmd_seed_demo(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.demo.seed import import_corpus, load_examples, plan_seed, run_seed
    from meeting_copilot.rag.llm import create_llm
    from meeting_copilot.rag.usage import FREE, price_for

    settings = _with_llm_overrides(settings, args)
    questions = load_examples(args.corpus)
    conn = _db(settings)
    embedder = create_embedder(settings.embedding_model)
    meetings, documents = import_corpus(conn, embedder, args.corpus, max_bytes=_max_bytes(settings))
    print(f"archive: {meetings} meetings and {documents} documents added")
    plan = plan_seed(conn, questions, refresh=args.refresh)
    if not plan.calls:
        print("demo cache is complete: nothing to compute")
        return 0
    llm = create_llm(settings)
    price = price_for(llm.provider, llm.model, settings)
    if not llm.local and price != FREE:
        worst = plan.worst_case_usd(price, llm.model)
        bound = "unknown (set MC_LLM_PRICE_*_PER_MTOK)" if worst is None else f"${worst:.4f}"
        print(f"{llm.provider}/{llm.model} is a paid API: {plan.calls} calls, worst case {bound}.")
        if not args.yes:
            print("Nothing was sent. Re-run with --yes to spend it.")
            return 2
    report = run_seed(
        conn, embedder, llm, settings, plan, questions, progress=lambda m: print(f"  {m}")
    )
    print(
        f"cached: {report.summaries} summaries, {report.replay_summaries} replay summaries,"
        f" {report.answers} example answers"
    )
    for error in report.errors:
        print(f"  failed: {error}", file=sys.stderr)
    return 1 if report.errors else 0


def server_options(settings: Settings) -> dict[str, object]:
    """uvicorn settings that depend on the mode."""
    if settings.mode is Mode.DEMO:
        # The public demo serves no WebSockets at all: the agent route is local-only, and
        # without a WebSocket implementation uvicorn answers an upgrade like any GET (404).
        # Beyond 200 open connections new ones get 503 instead of exhausting threads.
        return {"ws": "none", "limit_concurrency": 200}
    from meeting_copilot.capture.protocol import MAX_MESSAGE_BYTES

    return {"ws": "auto", "ws_max_size": MAX_MESSAGE_BYTES, "limit_concurrency": None}


def cmd_serve(settings: Settings, _args: argparse.Namespace) -> int:
    import uvicorn

    from meeting_copilot.api import create_app

    if settings.mode is Mode.DEMO:
        from meeting_copilot.rag.llm import create_llm
        from meeting_copilot.rag.usage import price_for

        llm = create_llm(settings)  # a missing key stops the server here, not a visitor
        if not llm.local and price_for(llm.provider, llm.model, settings) is None:
            print(
                f"{llm.provider}/{llm.model} has no known price, so the daily budget could"
                " not cap a public demo. Pick a model with a built-in price or set"
                " MC_LLM_PRICE_INPUT_PER_MTOK and MC_LLM_PRICE_OUTPUT_PER_MTOK.",
                file=sys.stderr,
            )
            return 2
    uvicorn.run(
        create_app(settings),
        host=settings.api_host,
        port=settings.api_port,
        # Client address and https from the reverse proxy, only when it is a trusted one.
        proxy_headers=True,
        forwarded_allow_ips=settings.forwarded_allow_ips,
        server_header=False,
        log_level=settings.log_level.lower(),
        **server_options(settings),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mc", description="Meeting Copilot")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("db-init", help="create or migrate the SQLite database")
    p.set_defaults(func=cmd_db_init)

    p = sub.add_parser("transcribe", help="transcribe an audio file and store it as a meeting")
    p.add_argument("file", type=Path)
    p.add_argument("--engine", choices=[e.value for e in STTEngineName])
    p.add_argument(
        "--split-stereo",
        action="store_true",
        help="2-channel file: left = me (microphone), right = them (system audio)",
    )
    p.add_argument("--title")
    p.add_argument("--glossary", type=Path)
    p.add_argument("--no-save", action="store_true", help="print only, do not store")
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser("bench", help="compare STT engines on recordings with a known text")
    p.add_argument(
        "--audio",
        type=Path,
        action="append",
        required=True,
        help="recording to score; repeat for several files",
    )
    p.add_argument("--reference", type=Path, required=True, help="exact text that was spoken")
    p.add_argument("--engines", default="whisper-mlx,nemotron-mlx")
    p.add_argument("--glossary", type=Path, default=Path("bench/glossary.toml"))
    p.add_argument("--no-stream", action="store_true", help="skip the streaming measurement")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("bench-tts", help="make a synthetic recording with the macOS voice Milena")
    p.add_argument("--text", type=Path, default=Path("bench/texts/standup_ru.txt"))
    p.add_argument("--out", type=Path, default=Path("data/bench/tts_milena.wav"))
    p.set_defaults(func=cmd_bench_tts)

    p = sub.add_parser("ingest", help="add .md / .txt / .pdf documents to the knowledge base")
    p.add_argument("paths", type=Path, nargs="+", help="files or folders")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("import-transcript", help="store a text transcript as a meeting")
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--glossary", type=Path)
    p.set_defaults(func=cmd_import_transcript)

    p = sub.add_parser("search", help="hybrid search over meetings and documents")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--mode", choices=["hybrid", "fts", "vector"], default="hybrid")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("reindex", help="rebuild search chunks and vectors")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--meeting", type=int, help="one meeting by id")
    target.add_argument("--all", action="store_true", help="everything, e.g. after a model change")
    p.add_argument(
        "--apply-glossary",
        action="store_true",
        help="recompute segment text from the raw transcript with the glossary first",
    )
    p.add_argument("--glossary", type=Path)
    p.set_defaults(func=cmd_reindex)

    p = sub.add_parser("kb-eval", help="retrieval quality and latency on the evaluation corpus")
    p.add_argument("--corpus", type=Path, default=Path("bench/kb"))
    p.add_argument("--embedding", choices=["e5-small", "fake"])
    p.add_argument("--glossary", type=Path)
    p.set_defaults(func=cmd_kb_eval)

    providers = [p.value for p in LLMProviderName]

    p = sub.add_parser("ask", help="answer a question from the knowledge base, with citations")
    p.add_argument("question")
    p.add_argument("--provider", choices=providers, help="override MC_LLM_PROVIDER")
    p.add_argument("--model", help="override MC_LLM_MODEL")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("usage", help="tokens and cost of model calls")
    p.add_argument("--days", type=int, default=7)
    p.set_defaults(func=cmd_usage)

    p = sub.add_parser("rag-eval", help="answer quality, refusals, injection, latency and cost")
    p.add_argument("--corpus", type=Path, default=Path("bench/kb"))
    p.add_argument("--provider", choices=providers, help="override MC_LLM_PROVIDER")
    p.add_argument("--model", help="override MC_LLM_MODEL")
    p.add_argument("--glossary", type=Path)
    p.add_argument("--yes", action="store_true", help="confirm spending on a paid API")
    p.add_argument(
        "--min-interval",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="pause between model calls, e.g. 6 for a 10 requests/minute free tier",
    )
    p.set_defaults(func=cmd_rag_eval)

    p = sub.add_parser(
        "seed-demo", help="load the demo archive and cache its summaries and example answers"
    )
    p.add_argument("--corpus", type=Path, default=Path("bench/kb"))
    p.add_argument("--provider", choices=providers, help="override MC_LLM_PROVIDER")
    p.add_argument("--model", help="override MC_LLM_MODEL")
    p.add_argument("--refresh", action="store_true", help="recompute what is already cached")
    p.add_argument("--yes", action="store_true", help="confirm spending on a paid API")
    p.set_defaults(func=cmd_seed_demo)

    p = sub.add_parser("serve", help="run the HTTP API (and the web UI)")
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request is noise
    try:
        with _cleanup:
            return int(args.func(settings, args))
    except (AudioDecodeError, KnowledgeBaseError, LLMError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
