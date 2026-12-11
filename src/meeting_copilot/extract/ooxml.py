"""Word (.docx), PowerPoint (.pptx) and Excel (.xlsx) without an Office library.

An Office file is a zip of XML parts (OOXML / Office Open XML). We read only the parts
that hold text, follow the package's own relationships to find them, and keep what makes
a citation precise: heading paths in Word, slide numbers and titles in PowerPoint, sheet
names and row ranges in Excel. Element names are matched by local name, so both the
usual ("transitional") and the "strict" OOXML namespaces work.

Why not python-docx / python-pptx / openpyxl: three dependencies (with lxml) to read text,
none of which bounds what a hostile package may make it unpack, and none of which keeps
slide notes, hidden runs and row ranges the way citations need them.
"""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
from collections.abc import Iterator
from datetime import datetime, timedelta
from xml.etree.ElementTree import Element

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring, iterparse

from meeting_copilot.extract import Extracted, ExtractError, Limits, Part

# ------------------------------------------------------------------------ package


def _local(tag: object) -> str:
    """Element or attribute name without its namespace: '{ns}p' -> 'p'."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _attr(el: Element, name: str) -> str | None:
    """Attribute by local name, whatever its namespace (w:val, r:id, plain id)."""
    for key, value in el.attrib.items():
        if _local(key) == name:
            return value
    return None


def _rel_id(el: Element) -> str | None:
    """The r:id attribute (a namespaced 'id'), not a plain 'id'."""
    for key, value in el.attrib.items():
        if key.startswith("{") and _local(key) == "id":
            return value
    return None


def _children(el: Element, name: str) -> Iterator[Element]:
    return (c for c in el if _local(c.tag) == name)


def _child(el: Element, name: str) -> Element | None:
    return next(_children(el, name), None)


def _descendants(el: Element, name: str) -> Iterator[Element]:
    return (d for d in el.iter() if _local(d.tag) == name)


class SafeZip:
    """An Office package with limits: a zip bomb, a million entries or a gigabyte part
    fail with ExtractError("too_large") before they cost memory.

    Sizes declared in the zip directory can lie, so each part is also read with a hard cap
    on the bytes actually produced. Part names are case-insensitive (OPC rules)."""

    def __init__(self, data: bytes, limits: Limits) -> None:
        self.limits = limits
        try:
            self._zip = zipfile.ZipFile(io.BytesIO(data))
            infos = self._zip.infolist()
        except (zipfile.BadZipFile, zipfile.LargeZipFile, ValueError, EOFError) as exc:
            raise ExtractError(
                "damaged", f"damaged zip package ({exc.__class__.__name__})"
            ) from exc
        if len(infos) > limits.max_zip_entries:
            raise ExtractError(
                "too_large", f"more than {limits.max_zip_entries} parts in the package"
            )
        if any(i.flag_bits & 0x1 for i in infos):
            raise ExtractError("encrypted", "encrypted parts in the package")
        self._by_name = {i.filename.lower(): i for i in infos}
        self._unpacked = 0

    def has(self, name: str) -> bool:
        return name.lstrip("/").lower() in self._by_name

    def read(self, name: str) -> bytes | None:
        info = self._by_name.get(name.lstrip("/").lower())
        if info is None:
            return None
        lim = self.limits
        if info.file_size > lim.max_part_bytes:
            raise ExtractError("too_large", f"part {info.filename} is over the size limit")
        if info.file_size > 2**20 and info.file_size > lim.max_ratio * max(info.compress_size, 1):
            raise ExtractError(
                "too_large", f"part {info.filename} is compressed suspiciously well (zip bomb?)"
            )
        try:
            with self._zip.open(info) as fh:
                data = fh.read(lim.max_part_bytes + 1)
        except (zipfile.BadZipFile, ValueError, EOFError, OSError, NotImplementedError) as exc:
            # NotImplementedError: a compression method zipfile does not know.
            raise ExtractError("damaged", f"cannot unpack part {info.filename}") from exc
        if len(data) > lim.max_part_bytes:
            raise ExtractError("too_large", f"part {info.filename} is over the size limit")
        self._unpacked += len(data)
        if self._unpacked > lim.max_unzipped_bytes:
            raise ExtractError("too_large", "the unpacked document is over the size limit")
        return data

    def xml(self, name: str) -> Element | None:
        data = self.read(name)
        if data is None:
            return None
        return parse_xml(data, name)

    def iter_xml(self, name: str, tag: str) -> Iterator[Element]:
        """Stream the elements named ``tag`` (a large sheet need not be one tree in memory).
        Each element is cleared after the caller is done with it."""
        data = self.read(name)
        if data is None:
            return
        try:
            for _event, el in iterparse(io.BytesIO(data), events=("end",), forbid_dtd=True):
                if _local(el.tag) == tag:
                    yield el
                    el.clear()
        except (DefusedXmlException, SyntaxError) as exc:  # ParseError is a SyntaxError
            raise ExtractError("damaged", f"invalid XML in {name}") from exc

    def relationships(self, part: str) -> dict[str, tuple[str, str]]:
        """rId -> (relationship type, target part name) for ``part``; external targets
        (links to web pages, other files) are dropped."""
        folder, base = posixpath.split(part.lstrip("/"))
        rels = self.xml(posixpath.join(folder, "_rels", base + ".rels"))
        out: dict[str, tuple[str, str]] = {}
        if rels is None:
            return out
        for rel in _children(rels, "Relationship"):
            rid, target, kind = rel.get("Id"), rel.get("Target"), rel.get("Type", "")
            if not rid or not target or rel.get("TargetMode") == "External":
                continue
            path = target.lstrip("/") if target.startswith("/") else posixpath.join(folder, target)
            path = posixpath.normpath(path)
            if path.startswith(".."):  # outside the package: nothing to read there
                continue
            out[rid] = (kind, path)
        return out


def parse_xml(data: bytes, name: str) -> Element:
    """XML from a package part. DTDs are refused outright (no Office part has one): no
    entity expansion ("billion laughs"), no external entities."""
    try:
        return fromstring(data, forbid_dtd=True)
    except (DefusedXmlException, SyntaxError) as exc:
        raise ExtractError("damaged", f"invalid XML in {name}") from exc


def _main_part(z: SafeZip, rel_suffix: str, default: str) -> str:
    """The package's main part, found through _rels/.rels (default if it is missing)."""
    for kind, path in z.relationships("").values():
        if kind.endswith(rel_suffix):
            return path
    return default


class _Budget:
    """Characters left for one document; parsers stop adding text when it runs out."""

    def __init__(self, limit: int) -> None:
        self.left = limit
        self.cut = False

    def take(self, text: str) -> str:
        if len(text) <= self.left:
            self.left -= len(text)
            return text
        self.cut = True
        text, self.left = text[: max(self.left, 0)], 0
        return text

    @property
    def spent(self) -> bool:
        return self.left <= 0


_SPACES = re.compile(r"[ \t ]+")


def _clean(text: str) -> str:
    """Spaces collapsed, empty lines dropped; blank lines between paragraphs kept (the
    chunker packs paragraphs, and a slide line or a table row is one)."""
    paragraphs = []
    for para in text.split("\n\n"):
        lines = (_SPACES.sub(" ", line).strip() for line in para.split("\n"))
        if joined := "\n".join(line for line in lines if line):
            paragraphs.append(joined)
    return "\n\n".join(paragraphs)


# --------------------------------------------------------------------------- Word

_HEADING_NAME = re.compile(r"^(?:heading|заголовок)\s*(\d)$", re.IGNORECASE)
MAX_HEADING_LEVEL = 6


def _docx_heading_levels(styles: Element | None) -> dict[str, int]:
    """styleId -> heading level (1-based) for paragraph styles that are headings, also
    through ``basedOn``. Style ids are localised ("1", "Heading1", "Заголовок1"), so the
    style's name and outline level decide, not its id."""
    if styles is None:
        return {}
    own: dict[str, int | None] = {}
    based: dict[str, str] = {}
    for style in _children(styles, "style"):
        if _attr(style, "type") not in (None, "paragraph"):
            continue
        sid = _attr(style, "styleId")
        if not sid:
            continue
        level: int | None = None
        name_el = _child(style, "name")
        name = (_attr(name_el, "val") or "") if name_el is not None else ""
        if (m := _HEADING_NAME.match(name.strip())) and int(m.group(1)) > 0:
            level = int(m.group(1))
        elif name.strip().lower() == "title":
            level = 1
        ppr = _child(style, "pPr")
        if level is None and ppr is not None and (ol := _child(ppr, "outlineLvl")) is not None:
            val = _attr(ol, "val")
            if val is not None and val.isdigit() and int(val) < 9:
                level = int(val) + 1
        own[sid] = level
        if (b := _child(style, "basedOn")) is not None and _attr(b, "val"):
            based[sid] = _attr(b, "val") or ""

    def resolve(sid: str, depth: int = 0) -> int | None:
        if own.get(sid) is not None or depth > 20:  # basedOn loops exist in broken files
            return own.get(sid)
        parent = based.get(sid)
        return resolve(parent, depth + 1) if parent else None

    levels = {sid: resolve(sid) for sid in own}
    return {sid: min(level, MAX_HEADING_LEVEL) for sid, level in levels.items() if level}


def _run_hidden(run: Element) -> bool:
    rpr = _child(run, "rPr")
    if rpr is None:
        return False
    for flag in ("vanish", "specVanish"):
        el = _child(rpr, flag)
        if el is not None and _attr(el, "val") not in ("0", "false", "off"):
            return True
    return False


def _docx_text(el: Element) -> str:
    """Visible text of a paragraph (or any run container), in document order.
    Left out: hidden runs, deleted and moved-away text, field codes."""
    out: list[str] = []
    for child in el:
        name = _local(child.tag)
        if name in ("del", "moveFrom", "instrText", "pPr", "rPr"):
            continue
        if name == "r":
            if _run_hidden(child):
                continue
            for item in child:
                part = _local(item.tag)
                if part == "t":
                    out.append(item.text or "")
                elif part in ("tab", "ptab"):
                    out.append(" ")
                elif part in ("br", "cr"):
                    out.append("\n")
                elif part == "noBreakHyphen":
                    out.append("-")
        else:  # hyperlink, ins, smartTag, sdt, fldSimple, customXml, ...
            out.append(_docx_text(child))
    return "".join(out)


def _paragraph_level(p: Element, levels: dict[str, int]) -> tuple[int | None, bool]:
    """(heading level or None, is a list item)."""
    ppr = _child(p, "pPr")
    if ppr is None:
        return None, False
    level = None
    if (style := _child(ppr, "pStyle")) is not None:
        level = levels.get(_attr(style, "val") or "")
    if level is None and (ol := _child(ppr, "outlineLvl")) is not None:
        val = _attr(ol, "val")
        if val is not None and val.isdigit() and int(val) < 9:
            level = min(int(val) + 1, MAX_HEADING_LEVEL)
    return level, _child(ppr, "numPr") is not None


def _table_rows(tbl: Element) -> Iterator[str]:
    for tr in _children(tbl, "tr"):
        cells = []
        for tc in _children(tr, "tc"):
            texts = [_docx_text(p) for p in _descendants(tc, "p")]
            cell = " ".join(t.strip() for t in texts if t.strip())
            if cell:
                cells.append(cell)
        if cells:
            yield " | ".join(cells)


def extract_docx(data: bytes, limits: Limits) -> Extracted:
    z = SafeZip(data, limits)
    main = _main_part(z, "/officeDocument", "word/document.xml")
    doc = z.xml(main)
    if doc is None:
        raise ExtractError("damaged", "no main document part (word/document.xml)")
    body = _child(doc, "body")
    if body is None:
        raise ExtractError("damaged", "the document has no body")
    rels = z.relationships(main)
    styles_path = next(
        (p for k, p in rels.values() if k.endswith("/styles")),
        posixpath.dirname(main) + "/styles.xml",
    )
    levels = _docx_heading_levels(z.xml(styles_path))
    budget = _Budget(limits.max_chars)
    parts: list[Part] = []
    headings: list[tuple[int, str]] = []
    lines: list[str] = []

    def flush() -> None:
        text = _clean("\n\n".join(lines))
        if text:
            section = " › ".join(h for _, h in headings) or None
            parts.append(Part(text=budget.take(text), section=section))
        lines.clear()

    def walk(container: Element) -> None:
        for el in container:
            if budget.spent:
                return
            name = _local(el.tag)
            if name == "p":
                text = _docx_text(el).strip()
                level, listed = _paragraph_level(el, levels)
                if level is not None and text:
                    flush()
                    while headings and headings[-1][0] >= level:
                        headings.pop()
                    headings.append((level, " ".join(text.split())))
                elif text:
                    lines.append(f"• {text}" if listed else text)
            elif name == "tbl":
                lines.extend(_table_rows(el))  # one paragraph per row
            elif name in ("sdt", "sdtContent", "customXml", "ins"):
                walk(el)

    walk(body)
    flush()
    # Footnotes and endnotes are part of what a reader sees; separators (ids -1, 0) are not.
    for kind, path in rels.values():
        if not kind.endswith(("/footnotes", "/endnotes")) or budget.spent:
            continue
        notes = z.xml(path)
        if notes is None:
            continue
        texts = []
        for note in notes:
            note_id = _attr(note, "id")
            if note_id is not None and note_id.lstrip("-").isdigit() and int(note_id) <= 0:
                continue
            texts.append(" ".join(_docx_text(p).strip() for p in _descendants(note, "p")))
        text = _clean("\n\n".join(t for t in texts if t.strip()))
        if text:
            label = "Сноски" if kind.endswith("/footnotes") else "Концевые сноски"
            parts.append(Part(text=budget.take(text), section=label))
    notes = ["text cut at the size limit"] if budget.cut else []
    return Extracted(kind="docx", parts=[p for p in parts if p.text], notes=notes)


# --------------------------------------------------------------------- PowerPoint

_SKIP_PLACEHOLDERS = {"sldNum", "dt", "ftr", "sldImg", "hdr"}
_TITLE_PLACEHOLDERS = {"title", "ctrTitle"}


def _placeholder(shape: Element) -> str | None:
    """Placeholder type of a shape ('title', 'body', ...); 'obj' for an untyped one."""
    for nv in shape:
        if _local(nv.tag).startswith("nv"):
            nvpr = _child(nv, "nvPr")
            if nvpr is not None and (ph := _child(nvpr, "ph")) is not None:
                return _attr(ph, "type") or "obj"
    return None


def _drawing_paragraphs(el: Element) -> list[str]:
    """Text of DrawingML paragraphs (a:p) under ``el``: shapes, table cells."""
    paras = []
    for p in el.iter():
        if _local(p.tag) != "p" or "drawingml" not in p.tag:  # a:p, not p:anything
            continue
        out = []
        for item in p:
            name = _local(item.tag)
            if name in ("r", "fld"):
                t = _child(item, "t")
                out.append(t.text or "" if t is not None else "")
            elif name == "br":
                out.append("\n")
        text = "".join(out).strip()
        if text:
            paras.append(text)
    return paras


def _slide_text(slide: Element) -> tuple[str | None, list[str]]:
    """(title, other paragraphs) of a slide, in the order of its shape tree."""
    title: str | None = None
    body: list[str] = []
    tree = next(_descendants(slide, "spTree"), None)
    if tree is None:
        return None, []

    def visit(container: Element) -> None:
        nonlocal title
        for shape in container:
            name = _local(shape.tag)
            if name == "grpSp":
                visit(shape)
                continue
            if name not in ("sp", "graphicFrame"):
                continue
            ph = _placeholder(shape)
            if ph in _SKIP_PLACEHOLDERS:
                continue
            paras = _drawing_paragraphs(shape)
            if not paras:
                continue
            if ph in _TITLE_PLACEHOLDERS and title is None:
                title = " ".join(" ".join(paras).split())
            elif name == "graphicFrame":  # a table: one line per row
                for tr in _descendants(shape, "tr"):
                    cells = [" ".join(_drawing_paragraphs(tc)) for tc in _children(tr, "tc")]
                    if any(cells):
                        body.append(" | ".join(c for c in cells if c))
            else:
                body.extend(paras)

    visit(tree)
    return title, body


def extract_pptx(data: bytes, limits: Limits) -> Extracted:
    z = SafeZip(data, limits)
    main = _main_part(z, "/officeDocument", "ppt/presentation.xml")
    pres = z.xml(main)
    if pres is None:
        raise ExtractError("damaged", "no presentation part (ppt/presentation.xml)")
    rels = z.relationships(main)
    order = [_rel_id(s) for s in _descendants(pres, "sldId")]
    slides = [rels[rid][1] for rid in order if rid in rels]
    if len(slides) > limits.max_slides:
        raise ExtractError("too_large", f"more than {limits.max_slides} slides")
    budget = _Budget(limits.max_chars)
    parts: list[Part] = []
    hidden = 0
    for number, path in enumerate(slides, start=1):
        if budget.spent:
            break
        slide = z.xml(path)
        if slide is None:
            continue
        if slide.get("show") in ("0", "false"):  # hidden slide: the audience never sees it
            hidden += 1
            continue
        title, body = _slide_text(slide)
        notes_text = ""
        for kind, notes_path in z.relationships(path).values():
            if kind.endswith("/notesSlide") and (notes := z.xml(notes_path)) is not None:
                _, notes_body = _slide_text(notes)
                notes_text = " ".join(notes_body)
        lines = ([title] if title else []) + body
        if notes_text:
            lines.append(f"Заметки докладчика: {notes_text}")
        text = _clean("\n\n".join(lines))
        if text:
            parts.append(Part(text=budget.take(text), page=number, section=title))
    notes = []
    if hidden:
        notes.append(f"hidden slides left out: {hidden}")
    if budget.cut:
        notes.append("text cut at the size limit")
    return Extracted(kind="pptx", parts=parts, pages=len(slides), notes=notes)


# -------------------------------------------------------------------------- Excel

# Built-in number formats that show dates or times (ECMA-376 18.8.30 and common locales).
_DATE_FORMAT_IDS = set(range(14, 23)) | set(range(27, 37)) | {45, 46, 47} | set(range(50, 59))
_QUOTED = re.compile(r'"[^"]*"|\\.|\[[^\]]*\]')
ROWS_PER_PART_WORDS = 120  # rows are grouped into citable ranges of about this many words


def _is_date_format(code: str) -> bool:
    """A custom number format shows a date when, outside quoted text and [colour] codes,
    it has day/month/year/hour letters. "0.00" or "# ##0 ₽" do not."""
    bare = _QUOTED.sub("", code).lower()
    return bool(re.search(r"[dmyhs]", bare)) and not re.fullmatch(r"[#0.,\s%e+\-]*", bare)


def _date_styles(styles: Element | None) -> set[int]:
    """Indexes of cell formats (cellXfs) that display dates."""
    if styles is None:
        return set()
    custom = {}
    for fmt in _descendants(styles, "numFmt"):
        fid, code = _attr(fmt, "numFmtId"), _attr(fmt, "formatCode")
        if fid and fid.isdigit() and code is not None:
            custom[int(fid)] = code
    xfs = next(_descendants(styles, "cellXfs"), None)
    out = set()
    if xfs is not None:
        for index, xf in enumerate(_children(xfs, "xf")):
            fid = _attr(xf, "numFmtId")
            if not fid or not fid.isdigit():
                continue
            fid_n = int(fid)
            if fid_n in _DATE_FORMAT_IDS or (fid_n in custom and _is_date_format(custom[fid_n])):
                out.add(index)
    return out


def _excel_date(serial: float, date1904: bool) -> str:
    base = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
    try:
        moment = base + timedelta(days=serial)
    except (OverflowError, ValueError):
        return str(serial)
    if moment.hour == moment.minute == moment.second == 0:
        return moment.strftime("%Y-%m-%d")
    return moment.strftime("%Y-%m-%d %H:%M")


def _number(text: str) -> str:
    try:
        value = float(text)
    except ValueError:
        return text
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


def _shared_strings(z: SafeZip, path: str | None, limits: Limits) -> list[str]:
    if path is None:
        return []
    out: list[str] = []
    for si in z.iter_xml(path, "si"):
        # Rich text has several runs; phonetic guides (rPh) are not part of the text.
        phonetic = {id(x) for r in _children(si, "rPh") for x in r.iter()}
        texts = [t.text or "" for t in _descendants(si, "t") if id(t) not in phonetic]
        out.append("".join(texts))
        if len(out) > limits.max_cells:
            raise ExtractError("too_large", f"more than {limits.max_cells} shared strings")
    return out


def _column(ref: str) -> str:
    return "".join(ch for ch in ref if ch.isalpha())


def extract_xlsx(data: bytes, limits: Limits) -> Extracted:
    z = SafeZip(data, limits)
    main = _main_part(z, "/officeDocument", "xl/workbook.xml")
    book = z.xml(main)
    if book is None:
        raise ExtractError("damaged", "no workbook part (xl/workbook.xml)")
    rels = z.relationships(main)
    by_type = {kind.rsplit("/", 1)[-1]: path for kind, path in rels.values()}
    shared = _shared_strings(z, by_type.get("sharedStrings"), limits)
    dates = _date_styles(z.xml(by_type["styles"]) if "styles" in by_type else None)
    pr = next(_descendants(book, "workbookPr"), None)
    date1904 = pr is not None and _attr(pr, "date1904") in ("1", "true")

    parts: list[Part] = []
    notes: list[str] = []
    budget = _Budget(limits.max_chars)
    cells_seen = 0
    sheets = list(_descendants(book, "sheet"))
    hidden = 0
    for sheet in sheets:
        name = " ".join((_attr(sheet, "name") or "Лист").split())
        if _attr(sheet, "state") in ("hidden", "veryHidden"):
            hidden += 1
            continue
        rid = _rel_id(sheet)
        if rid not in rels or budget.spent:
            continue
        header: list[tuple[str, str]] | None = None  # (column, title)
        rows: list[tuple[int, str]] = []  # (row number, "Column: value; ...")
        for row in z.iter_xml(rels[rid][1], "row"):
            values: list[tuple[str, str]] = []
            for c in _children(row, "c"):
                value = _cell_value(c, shared, dates, date1904)
                if value:
                    values.append((_column(c.get("r", "")), " ".join(value.split())))
            if not values:
                continue
            cells_seen += len(values)
            if cells_seen > limits.max_cells:
                raise ExtractError("too_large", f"more than {limits.max_cells} filled cells")
            last = rows[-1][0] if rows else 0
            row_no = int(r) if (r := row.get("r", "")).isdigit() else last + 1
            words_only = all(not _looks_numeric(v) for _, v in values)
            if header is None and not rows and len(values) >= 2 and words_only:
                header = values  # the first row of words names the columns
                continue
            titles = dict(header or [])
            rows.append(
                (
                    row_no,
                    "; ".join(f"{titles[col]}: {v}" if col in titles else v for col, v in values),
                )
            )
        parts.extend(_row_parts(name, rows, budget))
    if hidden:
        notes.append(f"hidden sheets left out: {hidden}")
    if budget.cut:
        notes.append("text cut at the size limit")
    return Extracted(kind="xlsx", parts=parts, pages=len(sheets) - hidden, notes=notes)


def _row_parts(sheet: str, rows: list[tuple[int, str]], budget: _Budget) -> list[Part]:
    """Rows grouped into citable ranges of about ROWS_PER_PART_WORDS words: "Бюджет,
    строки 2–14". Every row repeats its column titles, so a range reads on its own."""
    parts: list[Part] = []
    block: list[tuple[int, str]] = []
    words = 0
    for row in [*rows, None]:
        if row is not None:
            block.append(row)
            words += len(row[1].split())
        if block and (row is None or words >= ROWS_PER_PART_WORDS):
            first, last = block[0][0], block[-1][0]
            where = f"строка {first}" if first == last else f"строки {first}–{last}"
            text = budget.take("\n\n".join(line for _, line in block))  # a row = a paragraph
            if text:
                parts.append(Part(text=text, section=f"{sheet}, {where}"))
            block, words = [], 0
        if budget.spent:
            break
    return parts


def _looks_numeric(text: str) -> bool:
    return bool(re.fullmatch(r"[\d\s.,:%+\-−]+", text))


def _cell_value(c: Element, shared: list[str], dates: set[int], date1904: bool) -> str:
    kind = c.get("t", "n")
    v = _child(c, "v")
    raw = v.text if v is not None and v.text is not None else ""
    if kind == "s":
        return shared[int(raw)] if raw.isdigit() and int(raw) < len(shared) else ""
    if kind == "inlineStr":
        inline = _child(c, "is")
        return (
            "".join(t.text or "" for t in _descendants(inline, "t")) if inline is not None else ""
        )
    if kind == "str":
        return raw
    if kind == "b":
        return "да" if raw == "1" else "нет"
    if kind == "e" or not raw:  # #DIV/0! and the like say nothing about the content
        return ""
    style = c.get("s", "")
    if style.isdigit() and int(style) in dates:
        try:
            return _excel_date(float(raw), date1904)
        except ValueError:
            return raw
    return _number(raw)
