"""Server-side verification of answers: nothing reaches the user as "sourced" unless it is.

Rules, applied to every provider:
* a citation counts only if its quote really occurs in the cited source (normalised for
  case, ё/е, quotes, dashes and whitespace; "..." may skip text inside a quote);
* "[N]" markers that point to a missing source or to an unverified quote are removed;
* an answer left with no verified citation is turned into a refusal - an unsupported
  answer is worse than none;
* links, URLs and Markdown images are removed (a planted instruction may try to make the
  model emit a link that leaks data when rendered).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from meeting_copilot.rag.llm import Source
from meeting_copilot.rag.prompt import NO_ANSWER

MIN_QUOTE_CHARS = 3

# Start of the quote block: a line beginning with the header word and a colon. The same
# pattern hides the block while streaming and splits it off for verification.
HEADER_WORDS = ("цитаты", "quotes", "citations")
_QUOTES_HEADER = re.compile(
    r"(?:\A|\n)[ \t]*(?:" + "|".join(HEADER_WORDS) + r")[ \t]*:", re.IGNORECASE
)
_QUOTE_LINE = re.compile(r"^\s*\[(\d+)\]\s*[:\-–—]?\s*[«\"“„']?(.*?)[»\"”']?\s*$")
_MARKER_GROUP = re.compile(r"\s?\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# Any Markdown link keeps only its label, whatever the target: https:, //host, javascript:...
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(
    r"(?:https?://|ftp://|www\.|(?<![\w/])//[\w.-]+\.[a-z]{2,}|javascript:|vbscript:"
    r"|data:[\w/+.-]+[;,])\S*",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")
LINK_PLACEHOLDER = "[ссылка удалена]"

_FOLD = str.maketrans(
    {
        "ё": "е",
        "‹": "<",
        "›": ">",
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
        "„": '"',
        "–": "-",
        "—": "-",
        " ": " ",
    }
)


def normalize(text: str) -> str:
    return " ".join(text.lower().translate(_FOLD).split())


# Transcript lines look like "[01:10] Собеседник (Олег): text". Models quote them in three
# ways: with the whole prefix, with the speaker label only, or across two utterances with
# both prefixes skipped. Each form is checked against the source with the same parts
# removed; the spoken words themselves must still match verbatim.
_TIMESTAMP = re.compile(r"\[\d+:\d{2}(?::\d{2})?\]\s*")
_SPEAKER = re.compile(r"(?<!\w)(Я|Собеседник|Спикер)(?:\s+\d{1,3})?(?:\s*\([^)\n]{1,40}\))?\s*:\s*")


def _forms(text: str) -> tuple[str, str]:
    without_time = _TIMESTAMP.sub(" ", text)
    return normalize(without_time), normalize(_SPEAKER.sub(" ", without_time))


_GAP = re.compile(r"\.\.\.|…")  # "..." or "…" may skip text inside a quote
MIN_PART_CHARS = 2  # with gaps, every part must say something: "а…б…в" proves nothing


def _quote_parts(quote: str) -> list[str]:
    """The non-empty pieces between gaps, trimmed of spaces, dots and quote marks."""
    return [part for p in _GAP.split(quote) if (part := p.strip(' ."…'))]


def _significant(part: str) -> int:
    return sum(ch.isalnum() for ch in part)


def _parts_in_order(parts: list[str], source: str) -> bool:
    pos = 0
    for part in parts:
        idx = source.find(part, pos)
        if idx < 0:
            return False
        pos = idx + len(part)
    return True


def quote_in_source(quote: str, source_text: str) -> bool:
    """True if every "..."-separated part of the quote occurs in the source, in order.

    The parts must carry text: at least MIN_QUOTE_CHARS letters or digits in all, and with
    gaps at least MIN_PART_CHARS in each part. Gaps alone ("………") or one-letter islands
    ("…а…") would otherwise match any source. Timestamps never matter. A speaker label in
    the quote must match the source (so a quote cannot move words into someone else's
    mouth); a quote without labels is matched against the source with its labels removed
    (quotes spanning two utterances).
    """
    with_labels, without_labels = (_quote_parts(q) for q in _forms(quote))
    content = [_significant(p) for p in without_labels]
    if not content or sum(content) < MIN_QUOTE_CHARS:
        return False
    if len(content) > 1 and min(content) < MIN_PART_CHARS:
        return False
    source_with_labels, source_without_labels = _forms(source_text)
    if _SPEAKER.search(_TIMESTAMP.sub(" ", quote)):
        # Or says less than the source does: «Собеседник:» for what «Собеседник 2:» said.
        # In a call, the summary may have quoted a line before its speaker was known.
        sides = normalize(_SPEAKER.sub(r"\1: ", _TIMESTAMP.sub(" ", source_text)))
        return _parts_in_order(with_labels, source_with_labels) or _parts_in_order(
            with_labels, sides
        )
    return _parts_in_order(without_labels, source_without_labels)


def strip_links(text: str) -> tuple[str, int]:
    """Remove Markdown images, keep only the label of Markdown links, replace bare URLs."""
    count = 0

    def image(_m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return ""

    def link(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return m.group(1)

    def url(_m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return LINK_PLACEHOLDER

    text = _MD_IMAGE.sub(image, text)
    text = _MD_LINK.sub(link, text)
    text = _URL.sub(url, text)
    return text, count


def is_no_answer(text: str) -> bool:
    return normalize(text).strip(" .!").replace(" ", "_").startswith(NO_ANSWER.lower())


@dataclass(frozen=True)
class VerifiedCitation:
    number: int
    quote: str
    source: Source


@dataclass
class VerifiedAnswer:
    text: str
    citations: list[VerifiedCitation]
    refused: bool = False
    reason: str | None = None  # no_answer | unverified (others are set by the pipeline)
    dropped: list[str] = field(default_factory=list)  # citations removed during checks
    removed_links: int = 0
    coverage: float = 0.0  # share of answer sentences that carry a verified marker


def _coverage(text: str) -> float:
    sentences = [s for s in _SENTENCE.split(text.strip()) if s.strip()]
    if not sentences:
        return 0.0
    return sum(1 for s in sentences if _MARKER_GROUP.search(s)) / len(sentences)


def _finish(
    body: str, verified: dict[int, str], used: list[int], sources_by_number, dropped: list[str]
) -> VerifiedAnswer:
    body, links = strip_links(body)
    body = re.sub(r"[ \t]+\n", "\n", re.sub(r"[ \t]{2,}", " ", body)).strip()
    citations = [VerifiedCitation(n, verified[n], sources_by_number[n]) for n in used]
    answer = VerifiedAnswer(body, citations, dropped=dropped, removed_links=links)
    if not citations:
        answer.refused, answer.reason = True, "unverified"
    answer.coverage = _coverage(body)
    return answer


def verify_marker_answer(raw: str, sources: list[Source]) -> VerifiedAnswer:
    """Answers written as text with [N] markers followed by a "ЦИТАТЫ:" block."""
    by_number = {s.number: s for s in sources}
    header = _QUOTES_HEADER.search(raw)
    body, quotes_block = (raw[: header.start()], raw[header.end() :]) if header else (raw, "")
    if is_no_answer(body):
        return VerifiedAnswer("", [], refused=True, reason="no_answer")

    verified: dict[int, str] = {}
    dropped: list[str] = []
    for line in quotes_block.splitlines():
        m = _QUOTE_LINE.match(line)
        if not m or not m.group(2).strip():
            continue
        number, quote = int(m.group(1)), m.group(2).strip()
        source = by_number.get(number)
        if source is None:
            dropped.append(f"[{number}]: no such source")
        elif not quote_in_source(quote, source.text):
            dropped.append(f"[{number}]: quote not found in the source")
        elif number not in verified:
            verified[number] = quote

    used: list[int] = []

    def keep_valid(m: re.Match[str]) -> str:
        numbers = [int(n) for n in re.split(r"\s*[,;]\s*", m.group(1))]
        valid = [n for n in numbers if n in verified]
        for n in numbers:
            if n not in verified:
                dropped.append(f"[{n}]: marker without a verified quote")
        for n in valid:
            if n not in used:
                used.append(n)
        return (" " + "".join(f"[{n}]" for n in valid)) if valid else ""

    body = _MARKER_GROUP.sub(keep_valid, body)
    if not used and verified:
        # Quotes check out but the model forgot the markers: cite at the end of the text.
        used = list(verified)
        body = body.rstrip() + " " + "".join(f"[{n}]" for n in used)
        dropped.append("markers missing in text; verified quotes attached at the end")
    return _finish(body, verified, used, by_number, list(dict.fromkeys(dropped)))


def verify_native_answer(
    blocks: list[tuple[str, list[tuple[int, str]]]], sources: list[Source]
) -> VerifiedAnswer:
    """Claude-style answers: text blocks, each with the citations the API attached to it."""
    by_number = {s.number: s for s in sources}
    if is_no_answer("".join(text for text, _ in blocks)):
        return VerifiedAnswer("", [], refused=True, reason="no_answer")
    verified: dict[int, str] = {}
    used: list[int] = []
    dropped: list[str] = []
    out: list[str] = []
    for text, cites in blocks:
        markers: list[int] = []
        for number, quote in cites:
            source = by_number.get(number)
            if source is None or not quote_in_source(quote, source.text):
                dropped.append(f"[{number}]: citation not found in the source")
                continue
            verified.setdefault(number, quote)
            if number not in markers:
                markers.append(number)
            if number not in used:
                used.append(number)
        out.append(text.rstrip() + "".join(f" [{n}]" for n in markers) if markers else text)
    body = "".join(out)
    return _finish(body, verified, used, by_number, dropped)


class QuoteBlockFilter:
    """Hides the quote block while marker-style answers stream: users see the answer text
    live; quotes are verified at the end and shown as structured citations.

    Text is released as soon as it cannot be the beginning of a header line. Only the
    current last line is held back, and only while it still reads like the start of
    "ЦИТАТЫ:" / "QUOTES:" / "CITATIONS:" (any case, split across chunks at any point).
    """

    def __init__(self) -> None:
        self.text = ""
        self.emitted = 0
        self.closed = False

    @staticmethod
    def _may_become_header(line: str) -> bool:
        compact = re.sub(r"[ \t]", "", line).lower()
        return any(f"{word}:".startswith(compact) for word in HEADER_WORDS)

    def feed(self, chunk: str) -> str:
        if self.closed:
            return ""
        self.text += chunk
        # Start one character early so a newline already released can still anchor a header.
        match = _QUOTES_HEADER.search(self.text, max(0, self.emitted - 1))
        if match:
            out = self.text[self.emitted : max(self.emitted, match.start())]
            self.closed = True
            return out
        last_break = self.text.rfind("\n")
        hold_from = max(last_break, 0)
        if not self._may_become_header(self.text[last_break + 1 :]):
            hold_from = len(self.text)
        hold_from = max(hold_from, self.emitted)
        out, self.emitted = self.text[self.emitted : hold_from], hold_from
        return out

    def flush(self) -> str:
        if self.closed:
            return ""
        out, self.emitted = self.text[self.emitted :], len(self.text)
        return out
