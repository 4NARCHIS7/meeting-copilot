"""Text out of untrusted files: Word, PowerPoint, Excel, PDF (scanned pages included) and
pictures, cut into parts that can be cited (a page, a slide, a range of rows, a section).

Every file is hostile until proven otherwise. A document comes from anyone who could put
a file in a connected folder or attach one to an e-mail, so:

* the type is decided by the first bytes, not by the name (``sniff``);
* parsers run in a separate, recycled worker process with a time limit, a CPU limit and
  no secrets in its environment (``worker``), and get an already opened file, never a
  path to follow;
* Office packages are read through ``ooxml.SafeZip``: limits on entries, on each part and
  on everything unpacked, on the compression ratio, and XML without DTDs or entities;
* what a person reading the document cannot see (hidden runs, hidden slides and sheets)
  is left out, since hidden text is the classic carrier of instructions for a model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import PurePath
from typing import Any

from meeting_copilot.constants import MIB
from meeting_copilot.notes import Note

MAX_DOCUMENT_CHARS = 2_000_000  # text kept per document, whatever its kind

# Kinds read in the main process (plain text), and kinds parsed in the worker.
TEXT_KINDS = frozenset({"md", "txt"})
BINARY_KINDS = frozenset({"pdf", "docx", "pptx", "xlsx", "image"})

SUFFIX_KINDS: dict[str, str] = {
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".pdf": "pdf",
    ".docx": "docx",
    ".docm": "docx",
    ".pptx": "pptx",
    ".pptm": "pptx",
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".heic": "image",
    ".tif": "image",
    ".tiff": "image",
    ".webp": "image",
    ".bmp": "image",
    ".gif": "image",
}

# What the user sees when a kind is named (CLI, UI, errors).
KIND_LABELS = {
    "md": "Markdown",
    "txt": "text",
    "pdf": "PDF",
    "docx": "Word",
    "pptx": "PowerPoint",
    "xlsx": "Excel",
    "image": "picture",
}


def kind_of(name: str) -> str | None:
    """The kind a file name claims (by extension); ``sniff`` checks the claim."""
    return SUFFIX_KINDS.get(PurePath(name).suffix.lower())


class ExtractError(Exception):
    """A file that cannot be read. ``code`` says why, for counting and for retry rules:

    unsupported  not a kind we read, or the content is not what the name says
    too_large    over a size, page, cell or pixel limit
    encrypted    password-protected
    damaged      the parser failed on it
    timeout      the worker took too long (killed)
    crashed      the worker died (out of memory, CPU limit, a parser bug)
    no_ocr       a picture of text, and no text recogniser is available
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def decode_text(data: bytes, max_chars: int = MAX_DOCUMENT_CHARS) -> str:
    """The text of a plain-text file (UTF-8, or cp1251 from older Russian Windows files).
    ExtractError("unsupported") for a binary file or one over ``max_chars``."""
    if b"\x00" in data:
        raise ExtractError("unsupported", "looks like a binary file, not text")
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - cp1251 decodes any byte sequence
        raise ExtractError("unsupported", "unknown text encoding")
    if len(text) > max_chars:
        raise ExtractError("unsupported", f"more than {max_chars:,} characters")
    return text


@dataclass(frozen=True)
class Limits:
    """How much of one file the parsers may read. Defaults suit documents a person writes;
    anything larger is far more likely an accident or an attack than a meeting note."""

    max_bytes: int = 50 * MIB  # the file itself
    max_chars: int = MAX_DOCUMENT_CHARS  # text kept per document
    max_pdf_pages: int = 300
    max_slides: int = 1_000
    max_cells: int = 300_000  # non-empty spreadsheet cells, all sheets together
    max_zip_entries: int = 5_000
    max_part_bytes: int = 64 * MIB  # one unpacked part of an Office package
    max_unzipped_bytes: int = 256 * MIB  # all parts read from one package
    max_ratio: int = 100  # unpacked / packed size of one part (bigger parts only)
    max_image_pixels: int = 80_000_000  # a 10,000 x 8,000 picture; bombs are far larger


@dataclass(frozen=True)
class Part:
    """One citable piece of a document. ``page``: PDF page or slide number (1-based);
    ``section``: heading path, slide title, or "sheet, rows 2–40"."""

    text: str
    page: int | None = None
    section: str | None = None


@dataclass
class Extracted:
    kind: str
    parts: list[Part] = field(default_factory=list)
    pages: int | None = None  # PDF pages, slides or sheets
    ocr_pages: list[int] = field(default_factory=list)  # 1-based pages that are pictures
    notes: list[Note] = field(default_factory=list)  # what was left out, for the user

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Extracted:
        return cls(
            kind=data["kind"],
            parts=[Part(**p) for p in data["parts"]],
            pages=data["pages"],
            ocr_pages=list(data["ocr_pages"]),
            notes=[Note(**n) for n in data["notes"]],
        )

    @property
    def chars(self) -> int:
        return sum(len(p.text) for p in self.parts)


# ------------------------------------------------------------------------- sniffing

_ZIP = b"PK\x03\x04"
_OLE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # legacy .doc/.xls/.ppt and encrypted OOXML


def _is_image(head: bytes) -> bool:
    return (
        head.startswith(
            (
                b"\x89PNG\r\n\x1a\n",
                b"\xff\xd8\xff",  # JPEG
                b"II*\x00",  # TIFF, little-endian
                b"MM\x00*",  # TIFF, big-endian
                b"GIF87a",
                b"GIF89a",
                b"BM",  # BMP
            )
        )
        or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
        or (head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"hevc"))
    )


def image_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a picture's header, without decoding it: PNG, GIF, BMP, JPEG
    and WebP. None for other formats (HEIC, TIFF: the system decoder checks those)."""
    import struct

    try:
        if data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
            return struct.unpack(">II", data[16:24])
        if data.startswith((b"GIF87a", b"GIF89a")):
            return struct.unpack("<HH", data[6:10])
        if data.startswith(b"BM"):
            w, h = struct.unpack("<ii", data[18:26])
            return abs(w), abs(h)
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            chunk = data[12:16]
            if chunk == b"VP8X":
                w = int.from_bytes(data[24:27], "little") + 1
                return w, int.from_bytes(data[27:30], "little") + 1
            if chunk == b"VP8L":
                bits = int.from_bytes(data[21:25], "little")
                return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
            if chunk == b"VP8 ":
                w, h = struct.unpack("<HH", data[26:30])
                return w & 0x3FFF, h & 0x3FFF
        if data.startswith(b"\xff\xd8"):
            i = 2
            while i + 9 < len(data):
                if data[i] != 0xFF:
                    return None
                marker = data[i + 1]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                length = int.from_bytes(data[i + 2 : i + 4], "big")
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # SOFn
                    h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                    return w, h
                i += 2 + length
    except struct.error:
        return None
    return None


def sniff(head: bytes, kind: str) -> None:
    """Check that the first bytes of a file match the kind its name claims.

    Raises ExtractError: a renamed executable is not parsed as a document, and an
    encrypted Word file (an OLE container, not a zip) gets a clear message."""
    if kind in TEXT_KINDS:
        if b"\x00" in head:
            raise ExtractError("unsupported", "looks like a binary file, not text")
        return
    if kind in ("docx", "pptx", "xlsx"):
        if head.startswith(_OLE):
            raise ExtractError(
                "encrypted", "password-protected, or the old binary format (.doc/.ppt/.xls)"
            )
        if not head.startswith(_ZIP):
            raise ExtractError("unsupported", f"not a {KIND_LABELS[kind]} file")
        return
    if kind == "pdf":
        if b"%PDF-" not in head[:1024]:
            raise ExtractError("unsupported", "not a PDF file")
        return
    if kind == "image":
        if not _is_image(head):
            raise ExtractError("unsupported", "not a picture")
        return
    raise ExtractError("unsupported", f"unsupported kind {kind!r}")


def extract_bytes(data: bytes, kind: str, limits: Limits) -> Extracted:
    """Parse a file's bytes. Runs inside the worker process (``worker``), never on a file
    the main process has not opened and checked itself."""
    if len(data) > limits.max_bytes:
        raise ExtractError("too_large", f"larger than {limits.max_bytes // MIB} MB")
    sniff(data[:1024], kind)
    if kind == "docx":
        from meeting_copilot.extract.ooxml import extract_docx

        return extract_docx(data, limits)
    if kind == "pptx":
        from meeting_copilot.extract.ooxml import extract_pptx

        return extract_pptx(data, limits)
    if kind == "xlsx":
        from meeting_copilot.extract.ooxml import extract_xlsx

        return extract_xlsx(data, limits)
    if kind == "pdf":
        from meeting_copilot.extract.pdf import extract_pdf

        return extract_pdf(data, limits)
    if kind == "image":
        # A "pixel bomb" (a tiny file declaring a gigapixel picture) is refused from its
        # header, before any decoder allocates for it.
        size = image_size(data)
        if size is not None and size[0] * size[1] > limits.max_image_pixels:
            raise ExtractError("too_large", f"picture {size[0]}×{size[1]} is over the pixel limit")
        # Nothing else to parse: the whole picture is one page for the recogniser.
        return Extracted(kind="image", pages=1, ocr_pages=[1])
    raise ExtractError("unsupported", f"kind {kind!r} is not parsed by the worker")
