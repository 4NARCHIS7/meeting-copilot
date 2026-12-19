"""What the commands share: the database connection, the glossary, LLM overrides."""

from __future__ import annotations

import argparse
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

from meeting_copilot.config import LLMProviderName, Settings
from meeting_copilot.constants import MIB
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary, load_effective_glossary

# Connections opened by the running command; main() closes them all when it returns.
cleanup = ExitStack()

SET_PRICES = "set MC_LLM_PRICE_INPUT_PER_MTOK and MC_LLM_PRICE_OUTPUT_PER_MTOK"


def open_conn(settings: Settings) -> sqlite3.Connection:
    return cleanup.enter_context(closing(open_db(settings.db_path)))


def load_glossary(
    settings: Settings, override: Path | None, conn: sqlite3.Connection | None = None
) -> Glossary:
    if override is not None:
        return Glossary.load(override)
    if conn is not None:
        return load_effective_glossary(conn, settings.glossary_path)
    if settings.db_path.exists():
        with closing(open_db(settings.db_path)) as db_conn:
            return load_effective_glossary(db_conn, settings.glossary_path)
    path = settings.glossary_path
    return Glossary.load(path) if path and Path(path).exists() else Glossary.empty()


def max_document_bytes(settings: Settings) -> int:
    return settings.max_document_mb * MIB


def with_llm_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    update: dict[str, object] = {}
    if getattr(args, "provider", None):
        update["llm_provider"] = LLMProviderName(args.provider)
        update["llm_model"] = None  # a model name of one provider is meaningless for another
    if getattr(args, "model", None):
        update["llm_model"] = args.model
    return settings.model_copy(update=update) if update else settings
