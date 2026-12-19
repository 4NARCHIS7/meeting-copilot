"""Command line entry point: ``uv run mc <command>``.

One module per group of commands, each with its ``add_parsers``: ``kb`` (database,
transcription, documents, search), ``bench``, ``answers`` (ask, usage, evals, demo cache),
``folders``, ``serve``, ``live``, ``mcp``, ``glossary`` and ``issues``; ``common`` holds
what they share. Heavy subcommands and exceptions are imported lazily inside ``main()`` so
``mc mcp`` keeps a minimal startup footprint.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING, Any

from meeting_copilot.config import ConfigError, load_settings

if TYPE_CHECKING:
    from meeting_copilot.cli.serve import server_options as server_options

__all__ = ["build_parser", "main", "server_options"]


def __getattr__(name: str) -> Any:
    if name == "server_options":
        from meeting_copilot.cli.serve import server_options

        return server_options
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_parser() -> argparse.ArgumentParser:
    from meeting_copilot.cli import (
        answers,
        bench,
        folders,
        glossary,
        issues,
        kb,
        live,
        mcp,
        serve,
    )

    parser = argparse.ArgumentParser(prog="mc", description="Meeting Copilot")
    sub = parser.add_subparsers(dest="command", required=True)
    for group in (kb, bench, answers, folders, serve, live, mcp, glossary, issues):
        group.add_parsers(sub)
    return parser


def _run_mcp(argv: list[str]) -> int:
    from meeting_copilot.cli import mcp

    parser = argparse.ArgumentParser(prog="mc", description="Meeting Copilot")
    sub = parser.add_subparsers(dest="command", required=True)
    mcp.add_parsers(sub)
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return int(mcp.cmd_mcp(settings, args))


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    if raw_argv and raw_argv[0] == "mcp":
        return _run_mcp(raw_argv)

    args = build_parser().parse_args(raw_argv)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request is noise

    from meeting_copilot.audio import AudioDecodeError
    from meeting_copilot.cli.common import cleanup
    from meeting_copilot.cli.folders import FolderCommandError
    from meeting_copilot.kb.embeddings import EmbeddingModelError
    from meeting_copilot.kb.store import KnowledgeBaseError
    from meeting_copilot.rag.llm import LLMError
    from meeting_copilot.stt.base import EngineUnavailableError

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
