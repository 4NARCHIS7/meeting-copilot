"""Meetings and the knowledge base: database, transcription, documents, search."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meeting_copilot.audio import load_tracks
from meeting_copilot.cli.common import cleanup, load_glossary, max_document_bytes, open_conn
from meeting_copilot.config import Mode, Settings, STTEngineName
from meeting_copilot.db import schema_version
from meeting_copilot.kb.embeddings import create_embedder
from meeting_copilot.kb.store import KnowledgeBaseError
from meeting_copilot.speakers import load_speakers
from meeting_copilot.stt import create_engine
from meeting_copilot.transcripts import format_timestamp, save_meeting, transcribe_tracks


def cmd_db_init(settings: Settings, _args: argparse.Namespace) -> int:
    conn = open_conn(settings)
    print(f"{settings.db_path}: schema v{schema_version(conn)}")
    return 0


def cmd_transcribe(settings: Settings, args: argparse.Namespace) -> int:
    engine = create_engine(args.engine or settings.stt_engine)
    tracks = load_tracks(args.file, split_stereo=args.split_stereo)
    segments = transcribe_tracks(
        tracks,
        engine,
        language=settings.stt_language,
        glossary=load_glossary(settings, args.glossary),
        speakers=load_speakers(settings.data_dir) if settings.speakers else None,
    )
    for seg in segments:
        print(f"[{format_timestamp(seg.t_start)}] {seg.who}: {seg.text}")
    if args.no_save:
        return 0
    conn = open_conn(settings)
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


def cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.store import EXTENDED_SUFFIXES, SUPPORTED_SUFFIXES, ingest_document

    # Local mode reads Word, PowerPoint, Excel and pictures too (in the isolated worker).
    extractor = None
    suffixes: frozenset[str] | dict[str, str] = SUPPORTED_SUFFIXES
    if settings.mode is Mode.LOCAL:
        from meeting_copilot.folders.sync import extractor_from

        extractor = cleanup.enter_context(extractor_from(settings))
        suffixes = EXTENDED_SUFFIXES
    files: list[Path] = []
    for path in args.paths:
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in suffixes)
        else:
            files.append(path)
    conn = open_conn(settings)
    embedder = create_embedder(settings.embedding_model)
    failed = 0
    for path in files:
        try:
            r = ingest_document(
                conn, embedder, path, max_bytes=max_document_bytes(settings), extractor=extractor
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

    conn = open_conn(settings)
    embedder = create_embedder(settings.embedding_model)
    glossary = load_glossary(settings, args.glossary)
    for path in args.files:
        meeting_id, chunks = import_transcript(
            conn, embedder, path, glossary=glossary, max_bytes=max_document_bytes(settings)
        )
        print(f"imported meeting #{meeting_id} from {path.name}: {chunks} chunks")
    return 0


def cmd_search(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.kb.search import search

    conn = open_conn(settings)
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

    conn = open_conn(settings)
    embedder = create_embedder(settings.embedding_model)
    glossary = load_glossary(settings, args.glossary) if args.apply_glossary else None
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
        glossary=load_glossary(settings, args.glossary),
    )
    md_path, json_path = save_report(report, settings.data_dir / "bench" / "reports")
    print(render_markdown(report).split("\n## Per question")[0])
    print(f"Report: {md_path}\nRaw data: {json_path}")
    return 0 if report.passed else 1


def add_parsers(sub: argparse._SubParsersAction) -> None:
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
