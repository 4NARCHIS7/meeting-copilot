"""Russian text for errors that reach the web UI or the Mac agent."""

import re
from pathlib import Path

import httpx2
import pytest

from meeting_copilot.audio import AudioDecodeError
from meeting_copilot.capture.vad import VADError
from meeting_copilot.extract import ExtractError
from meeting_copilot.kb.embeddings import EmbeddingModelError
from meeting_copilot.kb.store import (
    DocumentError,
    EmbeddingMismatchError,
    KnowledgeBaseError,
    NotFoundError,
    QuotaError,
)
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.rag.summary import SummaryBudgetError
from meeting_copilot.stt.base import mlx_missing, weights_unavailable
from meeting_copilot.ui_text import INTERNAL, UNREADABLE, UserError, user_message

SRC = Path(__file__).parents[1] / "src" / "meeting_copilot"


def test_every_reason_a_file_is_refused_has_russian_text():
    """A new ExtractError or DocumentError code without a text would reach the UI as
    "файл не удалось прочитать": say what it means instead."""
    codes = set()
    for path in SRC.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        codes |= set(re.findall(r'ExtractError\(\s*"(\w+)"', source))
        codes |= set(re.findall(r'DocumentError\([^)]*code="(\w+)"', source, re.DOTALL))
    assert {"unsupported", "damaged", "no_text"} <= codes  # the search itself works
    assert codes - UNREADABLE.keys() == set()


@pytest.mark.parametrize(
    ("exc", "text"),
    [
        (
            DocumentError("notes.pdf", "encrypted PDFs are not supported", code="encrypted"),
            "notes.pdf: файл защищён паролем",
        ),
        (
            QuotaError("big.md", "900 search fragments, only 10 more allowed"),
            "big.md: документ не помещается в лимит фрагментов поиска",
        ),
        (
            ExtractError("timeout", "the worker took 30 s"),
            "Разбор файла занял слишком много времени",
        ),
        (
            DocumentError("x.pdf", "something new", code="brand_new"),
            "x.pdf: файл не удалось прочитать",
        ),
        (NotFoundError("Meeting #3 does not exist"), "Не найдено"),
        (
            SummaryBudgetError("the daily model budget is spent"),
            "Дневной лимит расходов на модель исчерпан",
        ),
        (
            LLMError("Claude API error 529: Overloaded"),
            "Не удалось получить ответ модели (Claude API error 529: Overloaded)",
        ),
        (UserError("Лимит песочницы"), "Лимит песочницы"),
    ],
)
def test_errors_are_worded_in_russian(exc, text):
    assert user_message(exc) == text


def test_errors_with_their_own_advice_keep_it():
    assert user_message(EmbeddingMismatchError("indexed with another model")).endswith(
        "mc reindex --all"
    )
    assert "MC_STT_ENGINE=fake" in user_message(mlx_missing("whisper-mlx"))
    offline = httpx2.ConnectError("403")
    assert user_message(weights_unavailable("nemotron-mlx", "org/model", offline)) == (
        "Не удалось скачать модель распознавания речи org/model: проверьте сеть"
    )
    no_e5 = EmbeddingModelError("cannot get the search model", repo="intfloat/e5")
    assert user_message(no_e5).startswith("Не удалось скачать модель поиска intfloat/e5")
    assert user_message(VADError("bad hash")) == "Детектор речи недоступен (bad hash)"
    assert user_message(AudioDecodeError("x.wav: no audio stream")) == (
        "Не удалось прочитать аудио (x.wav: no audio stream)"
    )
    assert user_message(KnowledgeBaseError("locked")) == "Ошибка базы знаний (locked)"


@pytest.mark.parametrize("exc", [RuntimeError("/srv/db.sqlite3 exploded"), KeyError("x")])
def test_anything_else_shows_no_internals(exc):
    assert user_message(exc) == INTERNAL
