"""Benchmarks: speech recognition and folder indexing."""

from __future__ import annotations

import argparse
from pathlib import Path

from meeting_copilot.cli.common import load_glossary
from meeting_copilot.config import Settings
from meeting_copilot.kb.embeddings import create_embedder
from meeting_copilot.stt import create_engine


def cmd_bench(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.bench.runner import render_markdown, run_bench, save_report

    reference = args.reference.read_text(encoding="utf-8")
    engines = [create_engine(name) for name in args.engines.split(",")]
    report = run_bench(
        args.audio,
        reference,
        engines,
        load_glossary(settings, args.glossary),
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


def add_parsers(sub: argparse._SubParsersAction) -> None:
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

    p = sub.add_parser(
        "bench-folders", help="indexing speed of a connected folder of generated documents"
    )
    p.add_argument("--sets", type=int, default=20, help="groups of one file of each kind")
    p.add_argument("--scans", type=int, default=3, help="scanned pages (macOS only)")
    p.add_argument("--embedding", choices=["e5-small", "fake"])
    p.set_defaults(func=cmd_bench_folders)
