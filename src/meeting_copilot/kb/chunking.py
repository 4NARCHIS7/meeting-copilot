"""Cutting meetings and documents into chunks: the units of search and of citation.

Each chunk carries a locator, so an answer can say where it came from:
a meeting time range, a PDF page or a Markdown heading path.

Sizes are counted in words. ~150 words of Russian is ~250 XLM-R tokens, well inside the
512-token window of the e5 embedding model, and short enough for a precise citation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from meeting_copilot.transcripts import StoredSegment, format_timestamp

TARGET_WORDS = 150
MAX_WORDS = 220

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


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


def _split_long(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split text longer than ``max_words`` by sentences, then by words as a last resort."""
    if _word_count(text) <= max_words:
        return [text]
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        words = sentence.split()
        while len(words) > max_words:
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if words:
            pieces.append(" ".join(words))
    return pieces


def pack(
    paragraphs: list[str], target: int = TARGET_WORDS, max_words: int = MAX_WORDS
) -> list[str]:
    """Greedily join paragraphs into blocks of about ``target`` words, never above ``max_words``."""
    blocks: list[str] = []
    current: list[str] = []
    size = 0
    for para in paragraphs:
        for piece in _split_long(para.strip(), max_words):
            n = _word_count(piece)
            if not n:
                continue
            if current and (size + n > max_words or size >= target):
                blocks.append("\n\n".join(current))
                current, size = [], 0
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
    return [re.sub(r"\s*\n\s*", " ", b).strip() for b in blocks if b.strip()]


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
            path = " › ".join(title for _, title in stack) or None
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
            stack.append((level, match.group(2).strip()))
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
