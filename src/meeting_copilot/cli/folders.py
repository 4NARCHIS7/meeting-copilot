"""Connected folders: kept in the knowledge base as their files change (ADR 0007)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meeting_copilot.cli.common import cleanup, open_conn
from meeting_copilot.config import Mode, Settings
from meeting_copilot.kb.embeddings import create_embedder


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

    conn = open_conn(settings)
    embedder = create_embedder(settings.embedding_model)
    extractor = cleanup.enter_context(extractor_from(settings))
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
    conn = open_conn(settings)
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


def add_parsers(sub: argparse._SubParsersAction) -> None:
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
