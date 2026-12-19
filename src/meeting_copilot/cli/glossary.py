"""``mc glossary``: manage IT glossary terms in the local database."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meeting_copilot.cli.common import load_glossary, open_conn
from meeting_copilot.config import Mode, Settings
from meeting_copilot.glossary import (
    GlossaryError,
    delete_term,
    ensure_seeded,
    list_terms,
    seed_from_toml,
    upsert_term,
)


def cmd_glossary(settings: Settings, args: argparse.Namespace) -> int:
    if settings.mode is Mode.DEMO:
        print("Glossary management is disabled in demo mode (MC_MODE=demo).", file=sys.stderr)
        return 2

    action = args.action
    if action == "apply":
        glossary = load_glossary(settings, None)
        print(glossary.apply(args.text))
        return 0

    conn = open_conn(settings)
    if action == "list":
        ensure_seeded(conn, settings.glossary_path)
        terms = list_terms(conn)
        if not terms:
            print("No glossary terms.")
            return 0
        for term in terms:
            variants = ", ".join(term["variants"]) if term["variants"] else "(no variants)"
            print(f"#{term['id']} {term['canonical']}: {variants}")
        return 0

    if action == "add":
        raw_variants = args.variants or ""
        variant_list = [v.strip() for v in raw_variants.split(",") if v.strip()]
        ensure_seeded(conn, settings.glossary_path)
        try:
            term = upsert_term(conn, args.canonical, variant_list)
        except GlossaryError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Saved #{term['id']} {term['canonical']} ({len(term['variants'])} variants)")
        return 0

    if action == "delete":
        ensure_seeded(conn, settings.glossary_path)
        if not delete_term(conn, args.id):
            print(f"Error: glossary term #{args.id} not found", file=sys.stderr)
            return 1
        print(f"Deleted glossary term #{args.id}")
        return 0

    if action == "import-toml":
        count = seed_from_toml(conn, args.path, overwrite=True)
        print(f"Imported {count} glossary terms from {args.path}")
        return 0

    raise AssertionError(action)  # pragma: no cover


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("glossary", help="manage IT glossary terms")
    gsub = p.add_subparsers(dest="action", required=True)

    gsub.add_parser("list", help="list glossary terms")

    add_p = gsub.add_parser("add", help="add or update a glossary term")
    add_p.add_argument("canonical")
    add_p.add_argument("--variants", default="", help="comma-separated STT variants")

    del_p = gsub.add_parser("delete", help="delete a glossary term by id")
    del_p.add_argument("id", type=int)

    imp_p = gsub.add_parser("import-toml", help="import glossary terms from a TOML file")
    imp_p.add_argument("path", type=Path)

    app_p = gsub.add_parser("apply", help="apply the effective glossary to sample text")
    app_p.add_argument("text")

    p.set_defaults(func=cmd_glossary)
