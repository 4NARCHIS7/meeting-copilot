"""Notes on files and folders: why something was not read, or not all of it.

A note is a code with up to two numbers. The command line and the logs show it in English
(``str(note)``, the texts below); the web UI shows the same code in Russian
(``ui_text.note_text``). A failed read is a note too: the ``ExtractError`` code, with its
English message kept as ``detail``. Connected folders store their notes as JSON next to
the English text (``folder_files.reason_codes``, ``folders.error_codes``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

# English text of each code; {n} and {total} are the note's numbers.
TEXTS = {
    # left out while reading an Office file or a PDF
    "hidden_slides": "hidden slides left out: {n}",
    "hidden_sheets": "hidden sheets left out: {n}",
    "hidden_rows": "hidden rows left out: {n}",
    "text_cut": "text cut at the size limit",
    "ocr_first_pages": "recognising the first {n} of {total} scanned pages",
    # a file of a connected folder
    "larger_than_mb": "larger than {n} MB",
    "symlink": "symbolic link: not followed",
    "no_text": "no text found",
    "ocr_waiting": "waiting for text recognition",
    "ocr_unavailable": (
        "waiting for text recognition: needs macOS and the ocr extra (uv sync --extra ocr)"
    ),
    "ocr_off": "waiting for text recognition: turned off (MC_FOLDERS_OCR=false)",
    "ocr_failed": "text recognition failed",
    "typed_pages_kept": "the typed pages stay searchable",
    "retry": "attempt {n} of {total}, tried again next pass",
    "gave_up": "failed {n} times in a row",
    # a connected folder as a whole
    "folder_unavailable": "folder unavailable",
    "too_many_files": "more than {n} files: not all were read, nothing was removed",
    "internal": "internal error, see the log",
}


@dataclass(frozen=True)
class Note:
    code: str
    n: int | None = None
    total: int | None = None
    detail: str | None = None  # English, from elsewhere: an error message, an OS error

    def __str__(self) -> str:
        template = TEXTS.get(self.code)
        if template is None:  # an ExtractError: its own message says it best
            return self.detail or self.code
        text = template.format(n=self.n, total=self.total)
        return f"{text} ({self.detail})" if self.detail else text


def english(notes: Iterable[Note]) -> str | None:
    """The notes as one English line, ``None`` when there are none."""
    return "; ".join(str(n) for n in notes) or None


def dump(notes: Iterable[Note]) -> str | None:
    """JSON for the database, ``None`` when there are no notes."""
    items = [{k: v for k, v in asdict(n).items() if v is not None} for n in notes]
    return json.dumps(items, ensure_ascii=False) if items else None


def load(text: str | None) -> list[Note]:
    """Notes read back from ``dump``; nothing for ``None`` (a row from before notes)."""
    return [Note(**item) for item in json.loads(text)] if text else []
