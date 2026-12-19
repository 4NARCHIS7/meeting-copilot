"""How fast a connected folder is indexed and kept in step (``mc bench-folders``).

A folder of generated documents (Word, PowerPoint, Excel, Markdown, text PDFs and,
where the system recogniser is, scans) goes through the passes a user sees:

1. first pass: every file read, parsed in the worker, chunked and embedded;
2. unchanged pass: the same folder again, which must read no file;
3. one file edited, one renamed, one deleted.

Every file has its own content (copies would be linked, not parsed), so the first pass
measures the real work. The report is saved next to the other benchmark reports.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path

from meeting_copilot.bench.office import (
    Sheet,
    Slide,
    docx_bytes,
    pdf_bytes,
    pptx_bytes,
    xlsx_bytes,
)
from meeting_copilot.constants import MIB
from meeting_copilot.db import open_db
from meeting_copilot.extract import ocr
from meeting_copilot.extract.worker import Extractor
from meeting_copilot.folders import add_folder
from meeting_copilot.folders.sync import SyncOptions, SyncReport, sync_folder
from meeting_copilot.kb.embeddings import Embedder

TEAMS = ["платежей", "заказов", "уведомлений", "поиска", "аналитики", "мобильной разработки"]


def make_folder(root: Path, sets: int, scans: int) -> dict[str, int]:
    """``sets`` groups of one file of each kind, each with its own text; ``scans``
    image-only PDF pages (drawn only on macOS). Returns files per kind."""
    root.mkdir(parents=True)
    counts: dict[str, int] = {}

    def put(rel: str, data: bytes, kind: str) -> None:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        counts[kind] = counts.get(kind, 0) + 1

    for i in range(sets):
        team = TEAMS[i % len(TEAMS)]
        put(
            f"Регламенты/runbook-{i:03}.docx",
            docx_bytes(
                [
                    ("h1", f"Регламент команды {team} №{i}"),
                    ("p", f"Дежурство меняется по понедельникам, порт сервиса {8000 + i}."),
                    ("h2", "Эскалация"),
                    ("p", f"Если инцидент не решён за {10 + i % 30} минут, звоним тимлиду."),
                    ("li", "проверить дашборд ошибок;"),
                    ("li", "написать в канал инцидентов."),
                    ("table", [["Роль", "Кто"], ["Дежурный", f"инженер {i}"]]),
                ]
            ),
            "docx",
        )
        put(
            f"Презентации/plan-{i:03}.pptx",
            pptx_bytes(
                [
                    Slide(f"План команды {team}, квартал {i % 4 + 1}", ["Цели", "Риски"]),
                    Slide(
                        "Цели",
                        [f"Снизить время ответа до {100 + i} мс.", "Покрыть тестами оплату."],
                        notes=f"Бюджет на задачу {i}: {50 + i} тысяч рублей.",
                    ),
                    Slide("Риски", ["Задержка поставщика", "Нехватка людей"]),
                ]
            ),
            "pptx",
        )
        put(
            f"Таблицы/costs-{i:03}.xlsx",
            xlsx_bytes(
                [
                    Sheet(
                        "Расходы",
                        [
                            ["Статья", "Сумма", "Дата"],
                            *(
                                [f"статья {i}-{r}", 1000 * (i + r), date(2027, 1 + r % 12, 1)]
                                for r in range(25)
                            ),
                        ],
                    )
                ]
            ),
            "xlsx",
        )
        put(
            f"Заметки/note-{i:03}.md",
            (
                f"# Заметка {i}\n\nОбсудили релиз команды {team}. Порт шлюза {9000 + i}.\n\n"
                "## Решения\n\n" + "Договорились проверять метрики после выкладки. " * 20
            ).encode(),
            "md",
        )
        put(
            f"PDF/report-{i:03}.pdf",
            pdf_bytes(
                [f"Weekly report {i}\nLatency p95 {120 + i} ms\nErrors {i % 7} per hour"] * 3
            ),
            "pdf",
        )
    if scans and sys.platform == "darwin":
        from meeting_copilot.bench.scans import write_scanned_pdf

        (root / "Сканы").mkdir()
        write_scanned_pdf(
            [
                [f"Скан протокола, страница {p + 1}.", f"Решение номер {p}: порт {7000 + p}."]
                for p in range(scans)
            ],
            root / "Сканы" / "protocol.pdf",
        )
        counts["scan pages"] = scans
    old = time.time() - 3600  # "settled": not being written right now
    for path in root.rglob("*"):
        os.utime(path, (old, old))
    return counts


@dataclass
class Pass:
    name: str
    seconds: float
    files: int
    read: int  # files hashed (opened and read through)
    report: dict = field(default_factory=dict)


@dataclass
class FolderBench:
    created_at: str
    embedding: str
    ocr: bool
    files: dict[str, int]
    bytes: int
    chunks: int
    passes: list[Pass]

    @property
    def first(self) -> Pass:
        return self.passes[0]


def _pass(conn, embedder, folder_id, extractor, name, options) -> Pass:
    t0 = time.perf_counter()
    report: SyncReport = sync_folder(conn, embedder, folder_id, extractor, options)
    seconds = time.perf_counter() - t0
    read = report.added + report.updated + report.touched + report.linked
    return Pass(name, round(seconds, 3), report.files, read, asdict(report))


def run_folder_bench(embedder: Embedder, *, sets: int = 20, scans: int = 3) -> FolderBench:
    with tempfile.TemporaryDirectory(prefix="mc-bench-folders-") as tmp:
        tmp_path = Path(tmp)
        root = tmp_path / "Документы"
        files = make_folder(root, sets, scans)
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        conn = open_db(tmp_path / "data" / "db.sqlite3")
        folder = add_folder(conn, root, data_dir=tmp_path / "data")
        options = SyncOptions(settle_s=0.0)
        with Extractor() as extractor:
            embedder.embed_passages(["прогрев"])  # model load is not indexing time
            passes = [_pass(conn, embedder, folder.id, extractor, "first pass", options)]
            passes.append(_pass(conn, embedder, folder.id, extractor, "unchanged", options))
            edited = root / "Заметки" / "note-000.md"
            edited.write_text(edited.read_text() + "\nДобавили пункт про откат.\n")
            passes.append(_pass(conn, embedder, folder.id, extractor, "1 file edited", options))
            moved = root / "Регламенты" / f"runbook-{sets - 1:03}.docx"
            shutil.move(moved, moved.with_name("renamed.docx"))
            passes.append(_pass(conn, embedder, folder.id, extractor, "1 file renamed", options))
            (root / "Таблицы" / f"costs-{sets - 1:03}.xlsx").unlink()
            passes.append(_pass(conn, embedder, folder.id, extractor, "1 file deleted", options))
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        conn.close()
    return FolderBench(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        embedding=embedder.name,
        ocr=ocr.installed(),
        files=files,
        bytes=size,
        chunks=chunks,
        passes=passes,
    )


def render_markdown(bench: FolderBench) -> str:
    first = bench.first
    total_files = first.files
    lines = [
        f"# Connected folder benchmark — {bench.created_at}",
        "",
        f"Embedding: `{bench.embedding}`. OCR: {'Vision' if bench.ocr else 'not available'}.",
        f"Folder: {total_files} files ("
        + ", ".join(f"{n} {k}" for k, n in bench.files.items())
        + f"), {bench.bytes / MIB:.1f} MB, {bench.chunks} chunks after the passes.",
        "",
        "| Pass | Time, s | Files read | Added | Changed | Renamed/copied | Removed | OCR pages |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in bench.passes:
        r = p.report
        lines.append(
            f"| {p.name} | {p.seconds:.2f} | {p.read} | {r['added']} | {r['updated']} |"
            f" {r['linked']} | {r['removed']} | {r['ocr_pages']} |"
        )
    rate = total_files / first.seconds if first.seconds else 0
    lines += [
        "",
        f"First pass: {rate:.1f} files/s, {bench.chunks / first.seconds:.0f} chunks/s"
        " (parsing in the worker, embedding, writing).",
        f"Unchanged folder: {bench.passes[1].seconds * 1000:.0f} ms for {total_files} files,"
        f" {bench.passes[1].read} files read.",
    ]
    return "\n".join(lines) + "\n"


def save_report(bench: FolderBench, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = bench.created_at[:19].replace(":", "").replace("-", "")  # local, no offset
    md = directory / f"folders-{stamp}.md"
    js = directory / f"folders-{stamp}.json"
    md.write_text(render_markdown(bench), encoding="utf-8")
    data = asdict(bench)
    js.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return md, js
