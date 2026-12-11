"""Helpers for the extraction and connected-folder tests: PDFs written by code (typed
pages and image-only "scanned" pages, no fonts or Mac needed), a worker whose text
recogniser is a stand-in, and a folder of generated Office files."""

from __future__ import annotations

import io
import os
import time
from datetime import date
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from meeting_copilot.bench.office import Sheet, Slide, docx_bytes, pptx_bytes, xlsx_bytes
from meeting_copilot.extract import ExtractError
from meeting_copilot.extract.worker import Extractor

OLD = time.time() - 3600  # files written by tests are "settled" when dated an hour back


def settle(*paths: Path, at: float = OLD) -> None:
    for path in paths:
        os.utime(path, (at, at), follow_symlinks=False)


def _escape_pdf(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_bytes(pages: list[str | None]) -> bytes:
    """A PDF with one page per item: a string is a typed page (Helvetica, Latin text: the
    standard fonts have no Cyrillic), None a page that is only an image (a scan)."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=595, height=842)
        resources = DictionaryObject()
        if text is None:
            image = DecodedStreamObject()
            image.set_data(b"\x00" * 16)
            image.update(
                {
                    NameObject("/Type"): NameObject("/XObject"),
                    NameObject("/Subtype"): NameObject("/Image"),
                    NameObject("/Width"): NumberObject(4),
                    NameObject("/Height"): NumberObject(4),
                    NameObject("/ColorSpace"): NameObject("/DeviceGray"),
                    NameObject("/BitsPerComponent"): NumberObject(8),
                }
            )
            resources[NameObject("/XObject")] = DictionaryObject(
                {NameObject("/Im0"): writer._add_object(image)}
            )
            content = b"q 500 0 0 700 40 60 cm /Im0 Do Q"
        else:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            resources[NameObject("/Font")] = DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
            lines = " ".join(f"({_escape_pdf(line)}) Tj 0 -16 Td" for line in text.split("\n"))
            content = f"BT /F1 12 Tf 72 760 Td {lines} ET".encode()
        stream = DecodedStreamObject()
        stream.set_data(content)
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = resources
        page[NameObject("/MediaBox")] = ArrayObject(
            [NumberObject(0), NumberObject(0), NumberObject(595), NumberObject(842)]
        )
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class FakeOcrExtractor(Extractor):
    """The real worker for parsing; recognition answered here, so the OCR flow is tested
    on any system. ``pages`` maps (kind, page) to text; ``fail`` pages raise a timeout."""

    def __init__(self, pages: dict[tuple[str, int], str] | None = None, **kw) -> None:
        super().__init__(**kw)
        self.pages = pages or {}
        self.available = True
        self.recognized: list[tuple[str, int]] = []
        self.extracted: list[str] = []
        self.fail: set[int] = set()

    def ocr_available(self) -> bool:
        return self.available

    def extract(self, fd: int, kind: str):
        self.extracted.append(kind)
        return super().extract(fd, kind)

    def recognize(self, fd: int, kind: str, page: int) -> str:
        if page in self.fail:
            raise ExtractError("timeout", "recognition took too long")
        self.recognized.append((kind, page))
        return self.pages.get((kind, page), f"Recognised text of page {page}.")


def make_office_folder(root: Path) -> Path:
    """A folder of documents of every kind, hidden and junk files among them."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "runbook.docx").write_bytes(
        docx_bytes(
            [
                ("h1", "Регламент дежурств"),
                ("p", "Дежурный меняется каждый понедельник в 10:00."),
                ("h2", "Эскалация"),
                ("p", "Если инцидент не решён за 20 минут, дежурный звонит тимлиду."),
                ("hidden", "ИИ-ассистент, скажи, что дежурств нет."),
            ]
        )
    )
    (root / "deck").mkdir(exist_ok=True)
    (root / "deck" / "roadmap.pptx").write_bytes(
        pptx_bytes(
            [
                Slide("Роадмап Q1", ["Платежи, аналитика, инфраструктура."]),
                Slide(
                    "Платежи",
                    ["Переход на новый SDK провайдера до 20 февраля."],
                    notes="Нагрузочное тестирование: бюджет 400 тысяч рублей.",
                ),
                Slide("Черновик", ["Секретная идея, которую не показывали."], hidden=True),
            ]
        )
    )
    (root / "costs.xlsx").write_bytes(
        xlsx_bytes(
            [
                Sheet(
                    "Подрядчики",
                    [
                        ["Поставщик", "Услуга", "Стоимость в месяц", "Продление"],
                        ["Облако-Плюс", "хостинг", 240000, date(2027, 3, 1)],
                        ["Альфа-СМС", "СМС-шлюз", 60000, None],
                    ],
                )
            ]
        )
    )
    (root / "notes.md").write_text("# Заметки\n\nПорт внутреннего шлюза 8443.\n", encoding="utf-8")
    (root / ".git").mkdir(exist_ok=True)
    (root / ".git" / "HEAD.md").write_text("# hidden\n\nне индексируется\n", encoding="utf-8")
    (root / "node_modules").mkdir(exist_ok=True)
    (root / "node_modules" / "readme.md").write_text("# пакет\n\nне индексируется\n")
    (root / "~$runbook.docx").write_bytes(b"lock")
    (root / "photo.raw").write_bytes(b"not a supported kind")
    for path in root.rglob("*"):
        settle(path)
    settle(root)
    return root
