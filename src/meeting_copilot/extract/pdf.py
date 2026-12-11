"""PDF text by page, and which pages are pictures of text (scans) to be recognised.

A page counts as scanned when its text layer has almost no letters but the page draws an
image: a scanner's output, a photographed contract, a slide exported as a picture. Pages
with no text and no image are blank and need nothing. A mixed document (typed pages and a
signed, scanned last page) gets its typed pages at once and the scanned ones from OCR.
"""

from __future__ import annotations

import io

from meeting_copilot.extract import Extracted, ExtractError, Limits, Part

# Fewer letters or digits than this on a page that draws an image: a picture of text.
# Page numbers and a scanner's footer ("Scanned by …") stay below it.
SCANNED_MAX_ALNUM = 40
MAX_XOBJECT_DEPTH = 4


def _draws_image(resources: object, depth: int = 0) -> bool:
    """Does a page (or a form it draws) use an image XObject?"""
    from pypdf.generic import DictionaryObject

    if depth > MAX_XOBJECT_DEPTH or not isinstance(resources, DictionaryObject):
        return False
    xobjects = resources.get("/XObject")
    xobjects = xobjects.get_object() if xobjects is not None else None
    if not isinstance(xobjects, DictionaryObject):
        return False
    for ref in xobjects.values():
        obj = ref.get_object()
        if not isinstance(obj, DictionaryObject):
            continue
        subtype = obj.get("/Subtype")
        if subtype == "/Image":
            return True
        if subtype == "/Form":
            inner = obj.get("/Resources")
            if _draws_image(inner.get_object() if inner is not None else None, depth + 1):
                return True
    return False


def pdf_pages(data: bytes, limits: Limits) -> tuple[list[str], list[int]]:
    """(text of each page, 1-based numbers of scanned pages). ExtractError on damaged,
    encrypted or too long documents."""
    from pypdf import PdfReader
    from pypdf.errors import DependencyError, PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractError("encrypted", "encrypted PDF")
        if len(reader.pages) > limits.max_pdf_pages:
            raise ExtractError("too_large", f"more than {limits.max_pdf_pages} pages")
        pages: list[str] = []
        scanned: list[int] = []
        total = 0
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            total += len(text)
            if total > limits.max_chars:
                raise ExtractError("too_large", f"more than {limits.max_chars:,} characters")
            if sum(ch.isalnum() for ch in text) < SCANNED_MAX_ALNUM:
                resources = page.get("/Resources")
                if _draws_image(resources.get_object() if resources is not None else None):
                    scanned.append(number)
            pages.append(text)
    except ExtractError:
        raise
    # A malformed file can make pypdf fail in many ways (see kb.store for the list): each
    # is a bad document, not a bug of ours.
    except (
        PyPdfError,
        DependencyError,
        NotImplementedError,
        RecursionError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        OSError,
    ) as exc:
        raise ExtractError("damaged", f"cannot read PDF ({exc.__class__.__name__})") from exc
    return pages, scanned


def extract_pdf(data: bytes, limits: Limits) -> Extracted:
    pages, scanned = pdf_pages(data, limits)
    skip = set(scanned)  # a scanned page's few letters are noise; OCR replaces them
    parts = [
        Part(text=text, page=number)
        for number, text in enumerate(pages, start=1)
        if number not in skip and text.strip()
    ]
    return Extracted(kind="pdf", parts=parts, pages=len(pages), ocr_pages=scanned)
