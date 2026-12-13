"""Command line entry point: ``uv run mc <command>``."""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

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
    from meeting_copilot.kb.store import EXTENDED_SUFFIXES, SUPPORTED_SUFFIXES, ingest_document

    # Local mode reads Word, PowerPoint, Excel and pictures too (in the isolated worker).
    extractor = None
    suffixes: frozenset[str] | dict[str, str] = SUPPORTED_SUFFIXES
    if settings.mode is Mode.LOCAL:
        from meeting_copilot.folders.sync import extractor_from

        extractor = _cleanup.enter_context(extractor_from(settings))
        suffixes = EXTENDED_SUFFIXES
    files: list[Path] = []
    for path in args.paths:
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in suffixes)
        else:
            files.append(path)
    conn = _db(settings)
    embedder = create_embedder(settings.embedding_model)
    failed = 0
    for path in files:
        try:
            r = ingest_document(
                conn, embedder, path, max_bytes=_max_bytes(settings), extractor=extractor
            )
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


def cmd_bench_folders(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.bench.folders import render_markdown, run_folder_bench, save_report

    bench = run_folder_bench(
        create_embedder(args.embedding or settings.embedding_model),
        sets=args.sets,
        scans=args.scans,
    )
    md_path, json_path = save_report(bench, settings.data_dir / "bench" / "reports")
    print(render_markdown(bench))
    print(f"Report: {md_path}\nRaw data: {json_path}")
    return 0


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


SET_PRICES = "set MC_LLM_PRICE_INPUT_PER_MTOK and MC_LLM_PRICE_OUTPUT_PER_MTOK"


def _with_llm_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    update: dict[str, object] = {}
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
                cost = "unknown price" if u["cost_usd"] is None else f"${u['cost_usd']:.6f}"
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
    if any(r.cost_usd is None for r in rows):
        print(f"Calls with an unknown cost are not counted: {SET_PRICES}.")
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
        bound = f"unknown ({SET_PRICES})" if worst is None else f"${worst:.4f}"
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
        bound = f"unknown ({SET_PRICES})" if worst is None else f"${worst:.4f}"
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


def server_options(settings: Settings) -> dict[str, Any]:
    """uvicorn settings that depend on the mode."""
    if settings.mode is Mode.DEMO:
        # The public demo serves no WebSockets at all: the agent route is local-only, and
        # without a WebSocket implementation uvicorn answers an upgrade like any GET (404).
        # Beyond 200 open connections new ones get 503 instead of exhausting threads.
        return {"ws": "none", "limit_concurrency": 200}
    from meeting_copilot.capture.protocol import MAX_MESSAGE_BYTES

    return {"ws": "auto", "ws_max_size": MAX_MESSAGE_BYTES, "limit_concurrency": None}


def cmd_serve(settings: Settings, _args: argparse.Namespace) -> int:
    from meeting_copilot.api import create_app
    from meeting_copilot.rag.llm import LLMError, create_llm
    from meeting_copilot.rag.usage import price_for

    if settings.mode is Mode.DEMO:
        llm = create_llm(settings)  # a missing key stops the server here, not a visitor
        if not llm.local and price_for(llm.provider, llm.model, settings) is None:
            print(
                f"{llm.provider}/{llm.model} has no known price, so the daily budget could"
                f" not cap a public demo. Pick a model with a built-in price or {SET_PRICES}.",
                file=sys.stderr,
            )
            return 2
    else:
        try:
            llm = create_llm(settings)
        except LLMError:
            llm = None  # no key yet: an answer says so itself, search works without one
        if llm and not llm.local and price_for(llm.provider, llm.model, settings) is None:
            print(
                f"Warning: {llm.provider}/{llm.model} has no known price, so its cost is not"
                f" logged and the daily budget does not cap it: {SET_PRICES}.",
                file=sys.stderr,
            )
    from meeting_copilot.jobs import remove_orphan_uploads

    remove_orphan_uploads(settings.data_dir)  # audio of jobs a crash took away
    # Local mode keeps connected folders in step while the server runs (ADR 0007).
    if not (settings.mode is Mode.LOCAL and settings.folders_watch):
        return _run_server(create_app(settings), settings)
    app = create_app(settings, watch_folders=True)
    try:
        return _run_server(app, settings)
    finally:
        app.state.folders.stop()


def _run_server(app, settings: Settings) -> int:
    import uvicorn

    uvicorn.run(
        app,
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


# ------------------------------------------------------------------- connected folders


def _local_only(settings: Settings) -> None:
    if settings.mode is not Mode.LOCAL:
        raise FolderCommandError("connected folders exist in local mode only (MC_MODE=local)")


class FolderCommandError(RuntimeError):
    pass


def _print_report(report) -> None:
    print(f"#{report.folder_id} {report.path}: {report.summary()}")
    for rel, why in report.problems[:20]:
        print(f"  ! {rel}: {why}")
    if len(report.problems) > 20:
        print(f"  … and {len(report.problems) - 20} more (mc folders show {report.folder_id})")


def _sync_folders(settings: Settings, folder_ids: list[int], *, ocr: bool, retry: bool) -> int:
    from dataclasses import replace

    from meeting_copilot.folders.sync import extractor_from, options_from, sync_folder

    conn = _db(settings)
    embedder = create_embedder(settings.embedding_model)
    extractor = _cleanup.enter_context(extractor_from(settings))
    options = replace(options_from(settings), ocr=ocr and settings.folders_ocr, retry_failed=retry)
    worst = 0
    for fid in folder_ids:
        report = sync_folder(conn, embedder, fid, extractor, options, data_dir=settings.data_dir)
        _print_report(report)
        worst = max(worst, 1 if report.error else 0)
    return worst


def cmd_folders(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.folders import (
        FolderError,
        add_folder,
        find_folder,
        folder_stats,
        list_folders,
        problem_files,
        remove_folder,
    )

    _local_only(settings)
    conn = _db(settings)
    try:
        if args.action == "add":
            folder = add_folder(conn, args.path, data_dir=settings.data_dir)
            print(f"connected #{folder.id} {folder.path}")
            if args.no_sync:
                return 0
            return _sync_folders(settings, [folder.id], ocr=not args.no_ocr, retry=False)
        if args.action == "list":
            folders = list_folders(conn)
            if not folders:
                print("No connected folders. Connect one: mc folders add ~/Documents/Work")
            for f in folders:
                st = folder_stats(conn, f.id)
                when = f.synced_at[:19].replace("T", " ") if f.synced_at else "never"
                line = (
                    f"#{f.id} {f.path}\n    {st['indexed']} indexed, {st['ocr']} waiting for OCR"
                    f" ({st['ocr_pages_pending']} pages), {st['skipped']} skipped,"
                    f" {st['failed']} failed; {st['documents']} documents,"
                    f" {st['chunks']} chunks; last sync {when} UTC"
                )
                if f.sync_ms is not None:
                    line += f" ({f.sync_ms} ms)"
                print(line + (f"\n    ! {f.error}" if f.error else ""))
            return 0
        folder = find_folder(conn, args.folder) if args.folder else None
        if args.action == "show":
            if folder is None:
                raise FolderError("which folder? mc folders show <number or path>")
            problems = problem_files(conn, folder.id)
            print(f"#{folder.id} {folder.path}")
            if not problems:
                print("    every file is searchable")
            for p in problems:
                extra = f", {p['ocr_pending']} pages to read" if p["ocr_pending"] else ""
                print(f"    {p['status']:<8} {p['rel_path']}: {p['reason'] or ''}{extra}")
            return 0
        if args.action == "remove":
            if folder is None:
                raise FolderError("which folder? mc folders remove <number or path>")
            removed = remove_folder(conn, folder.id)
            print(
                f"disconnected #{folder.id} {folder.path}: {removed['files']} files and"
                f" {removed['documents']} documents left the index (the files are untouched)"
            )
            return 0
        if args.action == "sync":
            ids = [folder.id] if folder else [f.id for f in list_folders(conn)]
            if not ids:
                print("No connected folders. Connect one: mc folders add ~/Documents/Work")
                return 0
            return _sync_folders(settings, ids, ocr=not args.no_ocr, retry=args.retry_failed)
        if args.action == "watch":
            return _watch_folders(settings)
    except FolderError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    raise AssertionError(args.action)  # pragma: no cover - argparse restricts the choices


def _watch_folders(settings: Settings) -> int:
    import time

    from meeting_copilot.folders.sync import SyncReport, extractor_from, options_from
    from meeting_copilot.folders.watch import FolderWatcher

    embedder = create_embedder(settings.embedding_model)
    watcher = FolderWatcher(
        settings.db_path,
        lambda: embedder,
        extractor_from(settings),
        options_from(settings),
        data_dir=settings.data_dir,
        rescan_s=settings.folders_rescan_minutes * 60,
    ).start()
    print("Watching connected folders; Ctrl-C to stop.")
    shown: dict[int, float] = {}
    try:
        while True:
            time.sleep(0.5)
            for state in watcher.status().values():
                last = state.get("last")
                if not last or shown.get(last["folder_id"]) == last["finished_at"]:
                    continue
                shown[last["folder_id"]] = last["finished_at"]
                report = SyncReport(**{k: v for k, v in last.items() if k != "finished_at"})
                if report.changed or report.error or report.failed:  # quiet passes: silent
                    _print_report(report)
    except KeyboardInterrupt:
        print("stopping…")
    finally:
        watcher.stop()
    return 0


def cmd_live_feed(settings: Settings, args: argparse.Namespace) -> int:
    from websockets.exceptions import InvalidHandshake, InvalidStatus
    from websockets.sync.client import connect

    from meeting_copilot.bench.metrics import wer
    from meeting_copilot.capture.feed import FeedError, feed_tracks
    from meeting_copilot.capture.protocol import AGENT_CLIENT, AGENT_PATH, MAX_MESSAGE_BYTES
    from meeting_copilot.transcripts import load_segments

    if args.speed is not None and args.speed <= 0:
        raise ValueError("--speed must be above 0")
    tracks = load_tracks(args.file, split_stereo=args.split_stereo)
    url = args.server or f"ws://{settings.api_host}:{settings.api_port}{AGENT_PATH}"
    speed = None if args.fast else (args.speed or 1.0)
    duration = max(t.duration_s for t in tracks)
    print(f"Feeding {args.file.name} ({duration:.0f} s, {len(tracks)} channel(s)) to {url}")

    def started(message: dict) -> None:
        print(
            f"Live session {message['session']} ({message['stt']}, {message['vad']}):"
            f" watch it on the Live screen, http://{settings.api_host}:{settings.api_port}/"
        )

    try:
        # No Origin header (a native client), the agent's own X-MC-Client value.
        with connect(
            url,
            additional_headers={"X-MC-Client": AGENT_CLIENT},
            max_size=MAX_MESSAGE_BYTES,
            open_timeout=10,
        ) as ws:

            class Link:
                send = ws.send

                @staticmethod
                def recv() -> str:
                    return str(ws.recv(timeout=900))  # the last phrases may take a while

            saved = feed_tracks(
                Link(),
                tracks,
                title=args.title or args.file.stem,
                summarize=not args.no_summary,
                speed=speed,
                on_started=started,
            )
    except InvalidStatus as exc:
        status = exc.response.status_code
        print(f"Error: the server refused the connection (HTTP {status})", file=sys.stderr)
        return 1
    except (OSError, InvalidHandshake, TimeoutError) as exc:
        print(f"Error: cannot reach {url}: {exc} (is `mc serve` running?)", file=sys.stderr)
        return 1
    except FeedError as exc:
        print(f"Error from the server: {exc}", file=sys.stderr)
        return 1

    stats = saved["stats"]
    print(
        f"Saved meeting #{saved['meeting_id']}: {saved['segments']} segments,"
        f" {saved['duration_s']:.0f} s of audio"
    )
    print(
        f"Phrases: {stats['finals']} final, {stats['drafts']} drafts,"
        f" {stats['echoes_dropped']} echoes dropped, {stats['failures']} failed"
    )
    if stats["latency_p50_s"] is not None:
        print(
            f"Latency from end of speech to final text: p50 {stats['latency_p50_s']:.2f} s,"
            f" p95 {stats['latency_p95_s']:.2f} s, max {stats['latency_max_s']:.2f} s"
        )
    if args.reference and saved["meeting_id"] is not None:
        # The same machine and data folder as the server (the agent is local-only).
        segments = load_segments(_db(settings), saved["meeting_id"])
        text = " ".join(s.text for s in segments)
        reference = args.reference.read_text(encoding="utf-8")
        print(f"WER against {args.reference.name}: {wer(reference, text):.1%}")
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

    p = sub.add_parser(
        "bench-folders", help="indexing speed of a connected folder of generated documents"
    )
    p.add_argument("--sets", type=int, default=20, help="groups of one file of each kind")
    p.add_argument("--scans", type=int, default=3, help="scanned pages (macOS only)")
    p.add_argument("--embedding", choices=["e5-small", "fake"])
    p.set_defaults(func=cmd_bench_folders)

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

    p = sub.add_parser(
        "folders", help="connected folders: kept in the knowledge base as their files change"
    )
    fsub = p.add_subparsers(dest="action", required=True)
    f = fsub.add_parser("add", help="connect a folder and index it")
    f.add_argument("path", type=Path)
    f.add_argument("--no-sync", action="store_true", help="connect only; index later")
    f.add_argument("--no-ocr", action="store_true", help="leave scans for a later sync")
    f.set_defaults(folder=None)
    f = fsub.add_parser("list", help="connected folders and their state")
    f.set_defaults(folder=None)
    f = fsub.add_parser("show", help="files of a folder that are not (fully) searchable")
    f.add_argument("folder", help="number (see list) or path")
    f = fsub.add_parser("remove", help="disconnect a folder (its files stay on disk)")
    f.add_argument("folder", help="number (see list) or path")
    f = fsub.add_parser("sync", help="bring the index up to date now")
    f.add_argument("folder", nargs="?", help="number or path; default: every folder")
    f.add_argument("--no-ocr", action="store_true", help="leave scans for a later sync")
    f.add_argument("--retry-failed", action="store_true", help="read failed files again")
    f = fsub.add_parser("watch", help="keep folders in step until Ctrl-C (mc serve does it too)")
    f.set_defaults(folder=None)
    p.set_defaults(func=cmd_folders)

    p = sub.add_parser("serve", help="run the HTTP API (and the web UI)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser(
        "live-feed",
        help="play a recording into the running server as a live call (tests the agent path)",
    )
    p.add_argument("file", type=Path)
    p.add_argument(
        "--split-stereo",
        action="store_true",
        help="2-channel file: left = me (microphone), right = them (system audio)",
    )
    p.add_argument("--title")
    p.add_argument("--speed", type=float, help="1 = real time (default), 2 = twice as fast")
    p.add_argument("--fast", action="store_true", help="send as fast as possible")
    p.add_argument("--no-summary", action="store_true", help="no rolling summary (no model)")
    p.add_argument(
        "--server", help="agent endpoint, default ws://<MC_API_HOST>:<port>/api/live/agent"
    )
    p.add_argument("--reference", type=Path, help="the true text, to print the word error rate")
    p.set_defaults(func=cmd_live_feed)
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
    except (
        AudioDecodeError,
        KnowledgeBaseError,
        LLMError,
        FileNotFoundError,
        ValueError,
        FolderCommandError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
