"""Minimal Word, PowerPoint and Excel files written by code: test fixtures and the
evaluation corpus (bench/kb/tools/make_office_docs.py) are generated, never downloaded.

The packages are small but valid OOXML (Word, PowerPoint, Excel, LibreOffice and Pages
open them), and they use what real files use and the parsers must handle: style-based
headings, hidden runs, footnotes, tables, slide titles and speaker notes, hidden slides
and sheets, shared strings, dates stored as serial numbers.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from datetime import date
from xml.sax.saxutils import escape

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def _zip(parts: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data.encode() if isinstance(data, str) else data)
    return buf.getvalue()


def _rels(items: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f'<Relationship Id="{rid}" Type="{_REL}/{kind}" Target="{target}"/>'
        for rid, kind, target in items
    )
    return f'{_HEAD}<Relationships xmlns="{_PKG}">{body}</Relationships>'


def _types(defaults: dict[str, str], overrides: dict[str, str]) -> str:
    d = "".join(f'<Default Extension="{e}" ContentType="{t}"/>' for e, t in defaults.items())
    o = "".join(f'<Override PartName="{p}" ContentType="{t}"/>' for p, t in overrides.items())
    return f'{_HEAD}<Types xmlns="{_CT}">{d}{o}</Types>'


_BASE_TYPES = {
    "rels": "application/vnd.openxmlformats-package.relationships+xml",
    "xml": "application/xml",
}
_OXML = "application/vnd.openxmlformats-officedocument"


def _t(text: str) -> str:
    return escape(text)


# ---------------------------------------------------------------------------- Word


def docx_bytes(blocks: list[tuple[str, object]], *, footnotes: list[str] | None = None) -> bytes:
    """Blocks: ("h1".."h3", text), ("p", text), ("li", text), ("hidden", text) - a run
    with w:vanish, ("table", [[cell, ...], ...]). Heading styles get localised ids ("1",
    "2", ...) with English names, as Russian Word writes them."""
    body: list[str] = []
    for kind, content in blocks:
        if kind in ("h1", "h2", "h3"):
            body.append(
                f'<w:p><w:pPr><w:pStyle w:val="{kind[1]}"/></w:pPr>'
                f"<w:r><w:t>{_t(str(content))}</w:t></w:r></w:p>"
            )
        elif kind == "p":
            body.append(f'<w:p><w:r><w:t xml:space="preserve">{_t(str(content))}</w:t></w:r></w:p>')
        elif kind == "li":
            body.append(
                '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>'
                f"<w:r><w:t>{_t(str(content))}</w:t></w:r></w:p>"
            )
        elif kind == "hidden":
            body.append(
                "<w:p><w:r><w:t>Видимый текст. </w:t></w:r>"
                f"<w:r><w:rPr><w:vanish/></w:rPr><w:t>{_t(str(content))}</w:t></w:r></w:p>"
            )
        elif kind == "table":
            rows = "".join(
                "<w:tr>"
                + "".join(f"<w:tc><w:p><w:r><w:t>{_t(c)}</w:t></w:r></w:p></w:tc>" for c in row)
                + "</w:tr>"
                for row in content  # type: ignore[attr-defined]
            )
            body.append(f"<w:tbl>{rows}</w:tbl>")
        else:
            raise ValueError(kind)
    refs = ""
    if footnotes:
        refs = "".join(
            "<w:p><w:r><w:t>См. сноску</w:t></w:r>"
            f'<w:r><w:footnoteReference w:id="{i}"/></w:r></w:p>'
            for i in range(1, len(footnotes) + 1)
        )
    document = (
        f'{_HEAD}<w:document xmlns:w="{_W}" xmlns:r="{_R}"><w:body>'
        f"{''.join(body)}{refs}<w:sectPr/></w:body></w:document>"
    )
    styles = (
        f'{_HEAD}<w:styles xmlns:w="{_W}">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="a"><w:name w:val="Normal"/></w:style>'
        + "".join(
            f'<w:style w:type="paragraph" w:styleId="{n}"><w:name w:val="heading {n}"/>'
            f'<w:basedOn w:val="a"/><w:pPr><w:outlineLvl w:val="{n - 1}"/></w:pPr></w:style>'
            for n in (1, 2, 3)
        )
        + "</w:styles>"
    )
    rels = [("rId1", "styles", "styles.xml")]
    parts: dict[str, str | bytes] = {"word/document.xml": document, "word/styles.xml": styles}
    overrides = {
        "/word/document.xml": f"{_OXML}.wordprocessingml.document.main+xml",
        "/word/styles.xml": f"{_OXML}.wordprocessingml.styles+xml",
    }
    if footnotes:
        notes = "".join(
            f'<w:footnote w:id="{i}"><w:p><w:r><w:t>{_t(text)}</w:t></w:r></w:p></w:footnote>'
            for i, text in enumerate(footnotes, start=1)
        )
        parts["word/footnotes.xml"] = (
            f'{_HEAD}<w:footnotes xmlns:w="{_W}">'
            '<w:footnote w:type="separator" w:id="-1">'
            "<w:p><w:r><w:separator/></w:r></w:p></w:footnote>"
            f"{notes}</w:footnotes>"
        )
        rels.append(("rId2", "footnotes", "footnotes.xml"))
        overrides["/word/footnotes.xml"] = f"{_OXML}.wordprocessingml.footnotes+xml"
    parts["word/_rels/document.xml.rels"] = _rels(rels)
    parts["_rels/.rels"] = _rels([("rId1", "officeDocument", "word/document.xml")])
    parts["[Content_Types].xml"] = _types(_BASE_TYPES, overrides)
    return _zip(parts)


# ---------------------------------------------------------------------- PowerPoint


@dataclass
class Slide:
    title: str | None = None
    body: list[str] = field(default_factory=list)
    notes: str | None = None
    hidden: bool = False
    table: list[list[str]] | None = None


def _sp(text_paras: list[str], ph: str | None, shape_id: int) -> str:
    ph_xml = f'<p:ph type="{ph}"/>' if ph else ""
    paras = "".join(f"<a:p><a:r><a:t>{_t(t)}</a:t></a:r></a:p>" for t in text_paras)
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Shape {shape_id}"/><p:cNvSpPr/>'
        f"<p:nvPr>{ph_xml}</p:nvPr></p:nvSpPr><p:spPr/>"
        f"<p:txBody><a:bodyPr/>{paras}</p:txBody></p:sp>"
    )


def _slide_xml(slide: Slide, number: int) -> str:
    shapes = []
    if slide.title:
        shapes.append(_sp([slide.title], "title", 2))
    if slide.body:
        shapes.append(_sp(slide.body, "body", 3))
    if slide.table:
        rows = "".join(
            "<a:tr>"
            + "".join(
                f"<a:tc><a:txBody><a:bodyPr/><a:p><a:r><a:t>{_t(c)}</a:t></a:r></a:p>"
                "</a:txBody></a:tc>"
                for c in row
            )
            + "</a:tr>"
            for row in slide.table
        )
        shapes.append(
            '<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="4" name="Table"/>'
            "<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr><p:xfrm/>"
            f'<a:graphic><a:graphicData uri="{_A}/table"><a:tbl>{rows}</a:tbl>'
            "</a:graphicData></a:graphic></p:graphicFrame>"
        )
    shapes.append(_sp([str(number)], "sldNum", 5))  # slide numbers are noise, not text
    show = ' show="0"' if slide.hidden else ""
    return (
        f'{_HEAD}<p:sld xmlns:a="{_A}" xmlns:r="{_R}" xmlns:p="{_P}"{show}><p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        f"<p:grpSpPr/>{''.join(shapes)}</p:spTree></p:cSld></p:sld>"
    )


def pptx_bytes(slides: list[Slide]) -> bytes:
    parts: dict[str, str | bytes] = {}
    overrides = {"/ppt/presentation.xml": f"{_OXML}.presentationml.presentation.main+xml"}
    ids, pres_rels = [], []
    for n, slide in enumerate(slides, start=1):
        parts[f"ppt/slides/slide{n}.xml"] = _slide_xml(slide, n)
        overrides[f"/ppt/slides/slide{n}.xml"] = f"{_OXML}.presentationml.slide+xml"
        pres_rels.append((f"rId{n}", "slide", f"slides/slide{n}.xml"))
        ids.append(f'<p:sldId id="{255 + n}" r:id="rId{n}"/>')
        slide_rels = []
        if slide.notes:
            parts[f"ppt/notesSlides/notesSlide{n}.xml"] = (
                f'{_HEAD}<p:notes xmlns:a="{_A}" xmlns:r="{_R}" xmlns:p="{_P}"><p:cSld><p:spTree>'
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                f"<p:grpSpPr/>{_sp(['Слайд'], 'sldImg', 2)}{_sp([slide.notes], 'body', 3)}"
                "</p:spTree></p:cSld></p:notes>"
            )
            overrides[f"/ppt/notesSlides/notesSlide{n}.xml"] = (
                f"{_OXML}.presentationml.notesSlide+xml"
            )
            slide_rels.append(("rId1", "notesSlide", f"../notesSlides/notesSlide{n}.xml"))
        parts[f"ppt/slides/_rels/slide{n}.xml.rels"] = _rels(slide_rels)
    parts["ppt/presentation.xml"] = (
        f'{_HEAD}<p:presentation xmlns:a="{_A}" xmlns:r="{_R}" xmlns:p="{_P}">'
        f'<p:sldIdLst>{"".join(ids)}</p:sldIdLst><p:sldSz cx="9144000" cy="6858000"/>'
        "</p:presentation>"
    )
    parts["ppt/_rels/presentation.xml.rels"] = _rels(pres_rels)
    parts["_rels/.rels"] = _rels([("rId1", "officeDocument", "ppt/presentation.xml")])
    parts["[Content_Types].xml"] = _types(_BASE_TYPES, overrides)
    return _zip(parts)


# --------------------------------------------------------------------------- Excel


@dataclass
class Sheet:
    name: str
    rows: list[list[object]]  # str, int, float, bool, date or None
    hidden: bool = False


def _col(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        name = chr(65 + rem) + name
    return name


def xlsx_bytes(sheets: list[Sheet]) -> bytes:
    shared: list[str] = []
    shared_index: dict[str, int] = {}

    def sid(text: str) -> int:
        if text not in shared_index:
            shared_index[text] = len(shared)
            shared.append(text)
        return shared_index[text]

    parts: dict[str, str | bytes] = {}
    overrides = {
        "/xl/workbook.xml": f"{_OXML}.spreadsheetml.sheet.main+xml",
        "/xl/sharedStrings.xml": f"{_OXML}.spreadsheetml.sharedStrings+xml",
        "/xl/styles.xml": f"{_OXML}.spreadsheetml.styles+xml",
    }
    book_sheets, book_rels = [], []
    for n, sheet in enumerate(sheets, start=1):
        rows_xml = []
        for r, row in enumerate(sheet.rows, start=1):
            cells = []
            for c, value in enumerate(row):
                ref = f"{_col(c)}{r}"
                if value is None:
                    continue
                if isinstance(value, bool):
                    cells.append(f'<c r="{ref}" t="b"><v>{int(value)}</v></c>')
                elif isinstance(value, date):
                    serial = (value - date(1899, 12, 30)).days
                    cells.append(f'<c r="{ref}" s="1"><v>{serial}</v></c>')
                elif isinstance(value, int | float):
                    cells.append(f'<c r="{ref}"><v>{value}</v></c>')
                else:
                    cells.append(f'<c r="{ref}" t="s"><v>{sid(str(value))}</v></c>')
            rows_xml.append(f'<row r="{r}">{"".join(cells)}</row>')
        parts[f"xl/worksheets/sheet{n}.xml"] = (
            f'{_HEAD}<worksheet xmlns="{_S}" xmlns:r="{_R}"><sheetData>'
            f"{''.join(rows_xml)}</sheetData></worksheet>"
        )
        overrides[f"/xl/worksheets/sheet{n}.xml"] = f"{_OXML}.spreadsheetml.worksheet+xml"
        state = ' state="hidden"' if sheet.hidden else ""
        book_sheets.append(f'<sheet name="{_t(sheet.name)}" sheetId="{n}"{state} r:id="rId{n}"/>')
        book_rels.append((f"rId{n}", "worksheet", f"worksheets/sheet{n}.xml"))
    k = len(sheets)
    book_rels += [
        (f"rId{k + 1}", "sharedStrings", "sharedStrings.xml"),
        (f"rId{k + 2}", "styles", "styles.xml"),
    ]
    parts["xl/workbook.xml"] = (
        f'{_HEAD}<workbook xmlns="{_S}" xmlns:r="{_R}"><sheets>{"".join(book_sheets)}'
        "</sheets></workbook>"
    )
    strings = "".join(f'<si><t xml:space="preserve">{_t(s)}</t></si>' for s in shared)
    parts["xl/sharedStrings.xml"] = (
        f'{_HEAD}<sst xmlns="{_S}" count="{len(shared)}" uniqueCount="{len(shared)}">'
        f"{strings}</sst>"
    )
    # Style 1 shows a date with a custom format (id 164), as a Russian Excel writes it.
    parts["xl/styles.xml"] = (
        f'{_HEAD}<styleSheet xmlns="{_S}"><numFmts count="1">'
        '<numFmt numFmtId="164" formatCode="DD.MM.YYYY"/></numFmts>'
        '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="164" applyNumberFormat="1"/>'
        "</cellXfs></styleSheet>"
    )
    parts["xl/_rels/workbook.xml.rels"] = _rels(book_rels)
    parts["_rels/.rels"] = _rels([("rId1", "officeDocument", "xl/workbook.xml")])
    parts["[Content_Types].xml"] = _types(_BASE_TYPES, overrides)
    return _zip(parts)


# ---------------------------------------------------------------------------- PDF


def _escape_pdf(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_bytes(pages: list[str | None]) -> bytes:
    """A PDF with one page per item: a string is a typed page (Helvetica, Latin text: the
    standard fonts have no Cyrillic), None a page that is only an image (a scan)."""
    from pypdf import PdfWriter
    from pypdf.generic import (
        ArrayObject,
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
        NumberObject,
    )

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
