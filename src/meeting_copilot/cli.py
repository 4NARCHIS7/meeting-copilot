"""Command line entry point: ``uv run mc <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from meeting_copilot.audio import AudioDecodeError, load_tracks
from meeting_copilot.config import ConfigError, Settings, STTEngineName, load_settings
from meeting_copilot.db import open_db, schema_version
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.embeddings import create_embedder
from meeting_copilot.kb.store import KnowledgeBaseError
from meeting_copilot.stt import create_engine
from meeting_copilot.transcripts import format_timestamp, save_meeting, transcribe_tracks

log = logging.getLogger("meeting_copilot")


def _glossary(settings: Settings, override: Path | None) -> Glossary:
    path = override or settings.glossary_path
    return Glossary.load(path) if path else Glossary.empty()


def cmd_db_init(settings: Settings, _args: argparse.Namespace) -> int:
    conn = open_db(settings.db_path)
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
    conn = open_db(settings.db_path)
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
    conn = open_db(settings.db_path)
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

    conn = open_db(settings.db_path)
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

    conn = open_db(settings.db_path)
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

    conn = open_db(settings.db_path)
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


def cmd_serve(settings: Settings, _args: argparse.Namespace) -> int:
    import uvicorn

    from meeting_copilot.api import create_app

    uvicorn.run(create_app(settings), host=settings.api_host, port=settings.api_port)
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

    p = sub.add_parser("serve", help="run the HTTP API on the configured loopback address")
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
    try:
        return int(args.func(settings, args))
    except (AudioDecodeError, KnowledgeBaseError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
