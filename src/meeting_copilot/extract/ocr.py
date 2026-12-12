"""Text recognition (OCR) with the recogniser built into macOS: the Vision framework, the
one that finds text in Photos and Preview. Local, free, Russian and English out of the box.

Runs inside the worker process only (``worker``): decoding an arbitrary picture or drawing
an arbitrary PDF page is no safer than parsing one. Needs the ``ocr`` extra (pyobjc); on
other systems, or without it, ``available()`` is False and scans stay unread (listed, with
the reason, and read later once a recogniser is there).
"""

from __future__ import annotations

import sys
from itertools import pairwise

from meeting_copilot.extract import ExtractError, Limits

RENDER_DPI = 200  # a PDF page is drawn at this resolution for the recogniser
MAX_SIDE_PX = 4096  # and never larger than this on its long side (a poster, a plan)
DEFAULT_LANGUAGES = ("ru-RU", "en-US")
PARAGRAPH_GAP = 1.2  # a vertical gap above this many line heights starts a paragraph


def installed() -> bool:
    """Could the worker recognise text? Checked without importing the frameworks (the
    server process never loads them; only the worker does)."""
    import importlib.util

    return sys.platform == "darwin" and all(
        importlib.util.find_spec(name) is not None for name in ("Vision", "Quartz")
    )


def available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import Quartz  # noqa: F401
        import Vision  # noqa: F401
    except ImportError:
        return False
    return True


def engine_id(languages: tuple[str, ...]) -> str:
    """Names the recogniser and its languages: the OCR cache key, so another language set
    reads a page again instead of reusing text read for other languages."""
    return "vision:" + ",".join(languages)


def _nsdata(data: bytes):
    from Foundation import NSData

    return NSData.dataWithBytes_length_(data, len(data))


def _image(data: bytes, limits: Limits):
    """A CGImage of a picture file, upright (EXIF orientation applied) and at most
    MAX_SIDE_PX on its long side. The size is checked from the header before decoding,
    so a "pixel bomb" (tiny file, gigapixel picture) is refused without being drawn."""
    import Quartz

    from meeting_copilot.extract import image_size

    declared = image_size(data)
    if declared is not None and declared[0] * declared[1] > limits.max_image_pixels:
        raise ExtractError(
            "too_large", f"picture {declared[0]}×{declared[1]} is over the pixel limit"
        )
    source = Quartz.CGImageSourceCreateWithData(_nsdata(data), None)
    if source is None or Quartz.CGImageSourceGetCount(source) < 1:
        raise ExtractError("damaged", "cannot read the picture")
    props = Quartz.CGImageSourceCopyPropertiesAtIndex(source, 0, None) or {}
    width, height = int(props.get("PixelWidth", 0)), int(props.get("PixelHeight", 0))
    if width <= 0 or height <= 0:
        raise ExtractError("damaged", "the picture has no size")
    if width * height > limits.max_image_pixels:
        raise ExtractError("too_large", f"picture {width}×{height} is over the pixel limit")
    options = {
        Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
        Quartz.kCGImageSourceThumbnailMaxPixelSize: min(max(width, height), MAX_SIDE_PX),
        Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
    }
    image = Quartz.CGImageSourceCreateThumbnailAtIndex(source, 0, options)
    if image is None:
        raise ExtractError("damaged", "cannot decode the picture")
    return image


def _pdf_page_image(data: bytes, page_no: int):
    """A grey CGImage of one PDF page at RENDER_DPI (capped), rotation applied."""
    import Quartz

    provider = Quartz.CGDataProviderCreateWithCFData(_nsdata(data))
    doc = Quartz.CGPDFDocumentCreateWithProvider(provider) if provider else None
    if doc is None:
        raise ExtractError("damaged", "cannot read PDF")
    if not Quartz.CGPDFDocumentIsUnlocked(doc):
        raise ExtractError("encrypted", "encrypted PDF")
    page = Quartz.CGPDFDocumentGetPage(doc, page_no)
    if page is None:
        raise ExtractError("damaged", f"the PDF has no page {page_no}")
    box = Quartz.CGPDFPageGetBoxRect(page, Quartz.kCGPDFCropBox)
    w, h = float(box.size.width), float(box.size.height)
    if w <= 0 or h <= 0:
        raise ExtractError("damaged", f"page {page_no} has no size")
    if Quartz.CGPDFPageGetRotationAngle(page) % 180 == 90:
        w, h = h, w
    scale = min(RENDER_DPI / 72, MAX_SIDE_PX / max(w, h))
    px_w, px_h = max(int(w * scale), 1), max(int(h * scale), 1)
    space = Quartz.CGColorSpaceCreateDeviceGray()
    ctx = Quartz.CGBitmapContextCreate(None, px_w, px_h, 8, 0, space, Quartz.kCGImageAlphaNone)
    if ctx is None:
        raise ExtractError("too_large", "the page does not fit in memory")
    Quartz.CGContextSetGrayFillColor(ctx, 1.0, 1.0)
    Quartz.CGContextFillRect(ctx, Quartz.CGRectMake(0, 0, px_w, px_h))
    Quartz.CGContextScaleCTM(ctx, scale, scale)
    transform = Quartz.CGPDFPageGetDrawingTransform(
        page, Quartz.kCGPDFCropBox, Quartz.CGRectMake(0, 0, w, h), 0, True
    )
    Quartz.CGContextConcatCTM(ctx, transform)
    Quartz.CGContextDrawPDFPage(ctx, page)
    image = Quartz.CGBitmapContextCreateImage(ctx)
    if image is None:
        raise ExtractError("damaged", f"cannot draw page {page_no}")
    return image


def _recognize(image, languages: tuple[str, ...]) -> str:
    import Vision

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, None)
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(list(languages))
    request.setUsesLanguageCorrection_(True)
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        raise ExtractError("damaged", f"text recognition failed: {error}")
    lines = []
    for observation in request.results() or []:
        candidates = observation.topCandidates_(1)
        if not candidates:
            continue
        box = observation.boundingBox()  # normalised, origin at the bottom left
        text = str(candidates[0].string()).strip()
        if text:
            lines.append(
                (
                    float(box.origin.y + box.size.height),
                    float(box.origin.x),
                    float(box.size.height),
                    text,
                )
            )
    return layout(lines)


def layout(lines: list[tuple[float, float, float, str]]) -> str:
    """Recognised lines (top, left, height, text) in reading order, top to bottom then
    left to right, with a blank line where the vertical gap says a paragraph ends."""
    if not lines:
        return ""
    lines = sorted(lines, key=lambda item: (-round(item[0], 2), item[1]))
    out = [lines[0][3]]
    for prev, cur in pairwise(lines):
        gap = (prev[0] - prev[2]) - cur[0]  # bottom of the previous line to top of this one
        height = max(min(prev[2], cur[2]), 1e-6)
        out.append("\n\n" if gap > PARAGRAPH_GAP * height else "\n")
        out.append(cur[3])
    return "".join(out)


def recognize(data: bytes, kind: str, page: int, languages: tuple[str, ...], limits: Limits) -> str:
    """Text of a picture (kind "image", page 1) or of one page of a PDF."""
    if not available():
        raise ExtractError("no_ocr", "no text recogniser (needs macOS and the ocr extra)")
    from objc import autorelease_pool

    with autorelease_pool():
        image = _image(data, limits) if kind == "image" else _pdf_page_image(data, page)
        return _recognize(image, languages)
