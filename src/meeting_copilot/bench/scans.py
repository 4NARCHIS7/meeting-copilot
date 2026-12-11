"""Pictures of text made by code (macOS only): a "scanned" PDF whose pages are images
with no text layer, and a screenshot-like PNG. Test fixtures and the evaluation corpus
(bench/kb/tools/make_scans.py) are generated, not downloaded.

Text is set with AppKit into a grey bitmap at 150 dpi and turned by a fraction of a degree,
as a sheet fed into a scanner would be; the recogniser has to cope with both.
"""

from __future__ import annotations

from pathlib import Path

DPI = 150
PAGE_PT = (595, 842)  # A4 in points


def _require_mac():
    try:
        import AppKit
        import Quartz
    except ImportError as exc:  # pragma: no cover - macOS with the ocr extra only
        raise RuntimeError("needs macOS and the ocr extra (pyobjc)") from exc
    return AppKit, Quartz


def render_page(
    paragraphs: list[str],
    *,
    size_pt: tuple[int, int] = PAGE_PT,
    font_pt: float = 14,
    tilt_deg: float = 0.6,
    dpi: int = DPI,
):
    """A CGImage of one page of text (grey, white background)."""
    AppKit, Quartz = _require_mac()
    scale = dpi / 72
    w, h = int(size_pt[0] * scale), int(size_pt[1] * scale)
    space = Quartz.CGColorSpaceCreateDeviceGray()
    ctx = Quartz.CGBitmapContextCreate(None, w, h, 8, 0, space, Quartz.kCGImageAlphaNone)
    Quartz.CGContextSetGrayFillColor(ctx, 1.0, 1.0)
    Quartz.CGContextFillRect(ctx, Quartz.CGRectMake(0, 0, w, h))
    Quartz.CGContextTranslateCTM(ctx, w / 2, h / 2)
    Quartz.CGContextRotateCTM(ctx, tilt_deg * 3.14159265 / 180)
    Quartz.CGContextTranslateCTM(ctx, -w / 2, -h / 2)
    graphics = AppKit.NSGraphicsContext.graphicsContextWithCGContext_flipped_(ctx, False)
    AppKit.NSGraphicsContext.saveGraphicsState()
    AppKit.NSGraphicsContext.setCurrentContext_(graphics)
    font = AppKit.NSFont.systemFontOfSize_(font_pt * scale)
    attrs = {
        AppKit.NSFontAttributeName: font,
        AppKit.NSForegroundColorAttributeName: AppKit.NSColor.blackColor(),
    }
    text = AppKit.NSAttributedString.alloc().initWithString_attributes_(
        "\n\n".join(paragraphs), attrs
    )
    margin = 60 * scale
    text.drawInRect_(AppKit.NSMakeRect(margin, margin, w - 2 * margin, h - 2 * margin))
    AppKit.NSGraphicsContext.restoreGraphicsState()
    return Quartz.CGBitmapContextCreateImage(ctx)


def write_png(image, path: Path) -> Path:
    _, Quartz = _require_mac()
    import CoreFoundation

    url = CoreFoundation.CFURLCreateWithFileSystemPath(None, str(path), 0, False)
    dest = Quartz.CGImageDestinationCreateWithURL(url, "public.png", 1, None)
    Quartz.CGImageDestinationAddImage(dest, image, None)
    if not Quartz.CGImageDestinationFinalize(dest):
        raise RuntimeError(f"cannot write {path}")
    return path


def write_scanned_pdf(pages: list[list[str]], path: Path, *, dpi: int = DPI) -> Path:
    """A PDF whose every page is only a picture: what a scanner produces."""
    _, Quartz = _require_mac()
    import CoreFoundation

    url = CoreFoundation.CFURLCreateWithFileSystemPath(None, str(path), 0, False)
    box = Quartz.CGRectMake(0, 0, *PAGE_PT)
    ctx = Quartz.CGPDFContextCreateWithURL(url, box, None)
    if ctx is None:  # Quartz returns NULL rather than raising (a missing folder, say)
        raise OSError(f"cannot write {path}")
    for paragraphs in pages:
        image = render_page(paragraphs, dpi=dpi)
        Quartz.CGContextBeginPage(ctx, box)
        Quartz.CGContextDrawImage(ctx, box, image)
        Quartz.CGContextEndPage(ctx)
    Quartz.CGPDFContextClose(ctx)
    return path
