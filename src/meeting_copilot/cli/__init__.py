"""Command line entry point: ``uv run mc <command>``.

One module per group of commands, each with its ``add_parsers``: ``kb`` (database,
transcription, documents, search), ``bench``, ``answers`` (ask, usage, evals, demo cache),
``folders``, ``serve`` and ``live``; ``common`` holds what they share.
"""

from __future__ import annotations

import argparse
import logging
import sys

from meeting_copilot.audio import AudioDecodeError
from meeting_copilot.cli import answers, bench, folders, kb, live, serve
from meeting_copilot.cli.common import cleanup
from meeting_copilot.cli.folders import FolderCommandError
from meeting_copilot.cli.serve import server_options
from meeting_copilot.config import ConfigError, load_settings
from meeting_copilot.kb.embeddings import EmbeddingModelError
from meeting_copilot.kb.store import KnowledgeBaseError
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.stt.base import EngineUnavailableError

__all__ = ["build_parser", "main", "server_options"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mc", description="Meeting Copilot")
    sub = parser.add_subparsers(dest="command", required=True)
    for group in (kb, bench, answers, folders, serve, live):
        group.add_parsers(sub)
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
        with cleanup:
            return int(args.func(settings, args))
    except (
        AudioDecodeError,
        KnowledgeBaseError,
        LLMError,
        FileNotFoundError,
        ValueError,
        FolderCommandError,
        EngineUnavailableError,  # no MLX here, or the speech model download failed
        EmbeddingModelError,  # the search model download failed
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
