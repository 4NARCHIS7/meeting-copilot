"""Cutting meetings and documents into chunks: the units of search and of citation.

Each chunk carries a locator, so an answer can say where it came from:
a meeting time range, a PDF page or a Markdown heading path.

Sizes are counted in words. ~150 words of Russian is ~250 XLM-R tokens, well inside the
512-token window of the e5 embedding model, and short enough for a precise citation.
Characters are capped too: a file with no spaces is one "word", and must still not become
one chunk of two million characters.

Every pattern here runs in linear time: documents come from visitors, and a regex that
backtracks (the old heading pattern did, on a heading padded with spaces) would hold the
CPU and the indexing lock for minutes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from meeting_copilot.extract import Part
from meeting_copilot.transcripts import StoredSegment, format_timestamp

TARGET_WORDS = 150
MAX_WORDS = 220
MAX_CHUNK_CHARS = 2000  # normal text reaches MAX_WORDS long before this
MAX_HEADING_CHARS = 100  # one heading in a section path
MAX_SECTION_CHARS = 200  # the whole path: it is shown, and quoted in every prompt

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")  # closing #'s are stripped in code, not here


def clip(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` characters, with "…" when cut."""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    text: str  # shown to the user and quoted in answers
    search_text: str  # what full-text search and embeddings see: context line + plain text
    t_start: float | None = None
    t_end: float | None = None
    page: int | None = None
    section: str | None = None


def _word_count(text: str) -> int:
    return len(text.split())


def _split_long(
    text: str, max_words: int = MAX_WORDS, max_chars: int = MAX_CHUNK_CHARS
) -> list[str]:
    """Split text above ``max_words`` or ``max_chars`` by sentences, then by words, and a
    "word" longer than ``max_chars`` (no spaces at all) into slices."""
    if _word_count(text) <= max_words and len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        current: list[str] = []
        chars = 0
        for raw_word in sentence.split():
            word = raw_word
            while len(word) > max_chars:
                pieces.append(word[:max_chars])
                word = word[max_chars:]
            if current and (len(current) >= max_words or chars + 1 + len(word) > max_chars):
                pieces.append(" ".join(current))
                current, chars = [], 0
            chars += len(word) + (1 if current else 0)
            current.append(word)
        if current:
            pieces.append(" ".join(current))
    return pieces


def pack(
    paragraphs: list[str],
    target: int = TARGET_WORDS,
    max_words: int = MAX_WORDS,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[str]:
    """Greedily join paragraphs into blocks of about ``target`` words, never above
    ``max_words`` or ``max_chars``."""
    blocks: list[str] = []
    current: list[str] = []
    size = chars = 0
    for para in paragraphs:
        for piece in _split_long(para.strip(), max_words, max_chars):
            n = _word_count(piece)
            if not n:
                continue
            too_long = chars + 2 + len(piece) > max_chars  # 2: the "\n\n" between pieces
            if current and (size + n > max_words or size >= target or too_long):
                blocks.append("\n\n".join(current))
                current, size, chars = [], 0, 0
            chars += len(piece) + (2 if current else 0)
            current.append(piece)
            size += n
    if current:
        blocks.append("\n\n".join(current))
    return blocks


# ----------------------------------------------------------------------------- meetings


def transcript_line(seg: StoredSegment) -> str:
    """ "[01:10] Собеседник (Олег): текст" - one utterance as shown and as quoted."""
    who = seg.label if not seg.speaker else f"{seg.label} ({seg.speaker})"
    return f"[{format_timestamp(seg.t_start)}] {who}: {seg.text}"


def chunk_meeting(
    segments: list[StoredSegment],
    *,
    context: str,
    target: int = TARGET_WORDS,
    max_words: int = MAX_WORDS,
) -> list[Chunk]:
    """Consecutive segments (both channels, in time order) grouped into windows.

    The last segment of a window is repeated at the start of the next one, so a question
    about something said right at a boundary still finds one chunk with the whole exchange.
    """
    segments = [s for s in sorted(segments, key=lambda s: (s.t_start, s.channel.value)) if s.text]
    windows: list[list[StoredSegment]] = []
    current: list[StoredSegment] = []
    size = 0
    for seg in segments:
        n = _word_count(seg.text)
        if current and (size + n > max_words or size >= target):
            windows.append(current)
            overlap = current[-1]
            carried = _word_count(overlap.text) <= target // 3
            current, size = ([overlap], _word_count(overlap.text)) if carried else ([], 0)
        current.append(seg)
        size += n
    if current:
        windows.append(current)

    chunks = []
    for i, window in enumerate(windows):
        plain = " ".join(s.text for s in window)
        chunks.append(
            Chunk(
                ordinal=i,
                text="\n".join(transcript_line(s) for s in window),
                search_text=f"{context}\n{plain}",
                t_start=window[0].t_start,
                t_end=max(s.t_end for s in window),
            )
        )
    return chunks


# ---------------------------------------------------------------------------- documents


def _paragraphs(text: str) -> list[str]:
    """Blank-line separated blocks; single line breaks inside a block become spaces."""
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
    # Not re.sub(r"\s*\n\s*", ...): on a long run of spaces it backtracks quadratically.
    return [joined for b in blocks if (joined := _join_lines(b))]


def _join_lines(block: str) -> str:
    return " ".join(stripped for line in block.split("\n") if (stripped := line.strip()))


def chunk_plain_text(text: str, *, context: str) -> list[Chunk]:
    return [
        Chunk(ordinal=i, text=block, search_text=f"{context}\n{block}")
        for i, block in enumerate(pack(_paragraphs(text)))
    ]


def chunk_markdown(text: str, *, context: str) -> list[Chunk]:
    """Chunks never cross a heading; each carries its heading path, e.g. "Деплой › Откат"."""
    sections: list[tuple[str | None, list[str]]] = []
    stack: list[tuple[int, str]] = []  # (heading level, title) from the top heading down
    body: list[str] = []
    in_code = False

    def flush() -> None:
        if any(line.strip() for line in body):
            path = clip(" › ".join(title for _, title in stack), MAX_SECTION_CHARS) or None
            sections.append((path, list(body)))
        body.clear()

    for line in text.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code  # "# comment" inside a code block is not a heading
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            title = match.group(2).rstrip().rstrip("#").strip()  # "## Title ##" -> "Title"
            stack.append((level, clip(title, MAX_HEADING_CHARS)))
        else:
            body.append(line)
    flush()

    chunks: list[Chunk] = []
    for section, lines in sections:
        heading = f"{context} › {section}" if section else context
        for block in pack(_paragraphs("\n".join(lines))):
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    text=block,
                    search_text=f"{heading}\n{block}",
                    section=section,
                )
            )
    return chunks


def chunk_pages(pages: list[str], *, context: str) -> list[Chunk]:
    """PDF: chunks never cross a page boundary, so every citation names one page."""
    chunks: list[Chunk] = []
    for page_no, page_text in enumerate(pages, start=1):
        for block in pack(_paragraphs(page_text)):
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    text=block,
                    search_text=f"{context}, стр. {page_no}\n{block}",
                    page=page_no,
                )
            )
    return chunks


def chunk_parts(parts: list[Part], *, context: str, unit: str = "стр.") -> list[Chunk]:
    """Extracted documents (``extract.Part``): chunks never cross a part, so every
    citation names one page, slide, range of rows or section. ``unit`` names what
    ``Part.page`` counts: "стр." for PDF pages, "слайд" for slides."""
    chunks: list[Chunk] = []
    for part in parts:
        section = clip(part.section, MAX_SECTION_CHARS) if part.section else None
        where = context
        if part.page is not None:
            where += f", {unit} {part.page}"
        if section:
            where += f" › {section}"
        for block in pack(_paragraphs(part.text)):
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    text=block,
                    search_text=f"{where}\n{block}",
                    page=part.page,
                    section=section,
                )
            )
    return chunks
