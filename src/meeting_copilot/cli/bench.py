"""Benchmarks: speech recognition, telling speakers apart and folder indexing."""

from __future__ import annotations

import argparse
import sys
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


def cmd_bench_speakers(settings: Settings, args: argparse.Namespace) -> int:
    from meeting_copilot.bench.speakers import bench_speakers
    from meeting_copilot.capture.vad import SileroVAD
    from meeting_copilot.speakers import CamPlusPlus

    if len(args.audio) != len(args.reference):
        print("Error: give one --reference for each --audio, in the same order", file=sys.stderr)
        return 2
    models = settings.data_dir / "models"
    vad, model = SileroVAD.load(models), CamPlusPlus.load(models)
    for audio, reference in zip(args.audio, args.reference, strict=True):
        s = bench_speakers(audio, reference, vad, model)
        print(
            f"{audio.name}: speech credited to the wrong person {s.error:.1%}"
            f" (at best {s.floor:.1%} with one speaker per phrase),"
            f" phrases right {s.phrases_right:.0%}, without a speaker {s.unlabelled:.1%},"
            f" voices {s.voices} for {s.people} people, {s.speech_s:.0f} s of speech"
        )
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
    p.add_argument("--engines", default="gigaam,whisper-mlx")
    p.add_argument("--glossary", type=Path, default=Path("bench/glossary.toml"))
    p.add_argument("--no-stream", action="store_true", help="skip the streaming measurement")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("bench-tts", help="make a synthetic recording with the macOS voice Milena")
    p.add_argument("--text", type=Path, default=Path("bench/texts/standup_ru.txt"))
    p.add_argument("--out", type=Path, default=Path("data/bench/tts_milena.wav"))
    p.set_defaults(func=cmd_bench_tts)

    p = sub.add_parser("bench-speakers", help="tell the voices of recordings apart and score it")
    p.add_argument("--audio", type=Path, action="append", required=True, help="repeatable")
    p.add_argument(
        "--reference",
        type=Path,
        action="append",
        required=True,
        help="who spoke when: RTTM, or CSV with start, end and speaker; one per --audio",
    )
    p.set_defaults(func=cmd_bench_speakers)

    p = sub.add_parser(
        "bench-folders", help="indexing speed of a connected folder of generated documents"
    )
    p.add_argument("--sets", type=int, default=20, help="groups of one file of each kind")
    p.add_argument("--scans", type=int, default=3, help="scanned pages (macOS only)")
    p.add_argument("--embedding", choices=["e5-small", "fake"])
    p.set_defaults(func=cmd_bench_folders)
