"""What the user reads when something fails, in Russian.

The rule (README, "Language"): code, logs, the ``mc`` command line and the docs are in
English; the web UI and the Mac agent speak Russian. Exceptions keep English messages, which
the command line and the logs show as they are. ``user_message`` words them for the user
where they leave the server. A detail that comes from elsewhere (a provider's own error
text, a file name, a setting's name) is kept as it is.
"""

from __future__ import annotations

from meeting_copilot.audio import AudioDecodeError
from meeting_copilot.capture.vad import VADError
from meeting_copilot.extract import ExtractError
from meeting_copilot.kb.embeddings import EmbeddingModelError
from meeting_copilot.kb.store import (
    DocumentError,
    EmbeddingMismatchError,
    KnowledgeBaseError,
    NotFoundError,
)
from meeting_copilot.rag.llm import LLMError
from meeting_copilot.rag.summary import SummaryBudgetError
from meeting_copilot.stt.base import EngineUnavailableError

INTERNAL = "Внутренняя ошибка сервера, подробности в логе"
BUDGET_SPENT = "Дневной лимит расходов на модель исчерпан"

# Why a file cannot be added: the codes of ExtractError and DocumentError.
UNREADABLE = {
    "unsupported": "такой формат не поддерживается, или содержимое не совпадает с расширением",
    "too_large": "файл больше допустимого: по размеру, числу страниц или символов",
    "encrypted": "файл защищён паролем",
    "damaged": "файл повреждён, прочитать его не удалось",
    "timeout": "разбор файла занял слишком много времени",
    "crashed": "разбор файла завершился сбоем",
    "no_ocr": "в файле только изображения страниц, а распознавание текста здесь недоступно",
    "no_text": "в файле не нашлось текста",
    "no_timestamps": "в стенограмме нет строк с отметками времени",
    "not_a_file": "это не обычный файл",
    "quota": "документ не помещается в лимит фрагментов поиска",
}
UNREADABLE_OTHER = "файл не удалось прочитать"

FOLDER_REASONS = {
    **UNREADABLE,
    "symlink": "символическая ссылка не индексируется",
    "ocr_disabled": "распознавание сканов отключено (MC_FOLDERS_OCR=false)",
    "ocr_pending": "ожидает распознавания текста со скана",
    "ocr_page_limit": "распознана только часть страниц по лимиту MC_FOLDERS_OCR_MAX_PAGES",
    "hidden_content": "проиндексирован, но скрытые слайды, листы или фрагменты пропущены",
    "ocr_failed": "не удалось распознать текст на скане",
}

FOLDER_ERRORS = {
    "folder_unavailable": "папка недоступна для чтения",
    "file_limit_reached": (
        "достигнут лимит числа файлов; часть файлов пропущена, удаления не выполнялись"
    ),
}


class UserError(Exception):
    """An error whose message is already worded for the user, in Russian."""


def llm_failed(detail: str) -> str:
    """The model provider failed; ``detail`` is its own text (English, kept as is)."""
    return f"Не удалось получить ответ модели ({detail})"


def user_message(exc: BaseException) -> str:
    """The user's text for ``exc``; ``INTERNAL`` for anything not meant to be shown."""
    if isinstance(exc, UserError):
        return str(exc)
    if isinstance(exc, DocumentError):
        return f"{exc.name}: {UNREADABLE.get(exc.code, UNREADABLE_OTHER)}"
    if isinstance(exc, ExtractError):
        return _sentence(UNREADABLE.get(exc.code, UNREADABLE_OTHER))
    if isinstance(exc, EmbeddingMismatchError):
        return (
            "База знаний проиндексирована другой моделью поиска:"
            " переиндексируйте её командой mc reindex --all"
        )
    if isinstance(exc, NotFoundError):
        return "Не найдено"
    if isinstance(exc, KnowledgeBaseError):
        return f"Ошибка базы знаний ({exc})"
    if isinstance(exc, SummaryBudgetError):
        return BUDGET_SPENT
    if isinstance(exc, LLMError):
        return llm_failed(str(exc))
    if isinstance(exc, EngineUnavailableError):
        if exc.code == "no_mlx":
            return (
                f"{exc.engine} работает только на Mac с Apple Silicon и установленным MLX"
                " (uv sync --extra mlx). На другой машине задайте MC_STT_ENGINE=fake"
            )
        if exc.code == "no_extra":
            return (
                f"Для {exc.engine} нужны дополнительные пакеты (uv sync --extra {exc.extra})."
                " Без них задайте MC_STT_ENGINE=fake"
            )
        return f"Не удалось скачать модель распознавания речи {exc.repo}: проверьте сеть"
    if isinstance(exc, EmbeddingModelError):
        return (
            f"Не удалось скачать модель поиска {exc.repo} (около 470 МБ, один раз):"
            " проверьте сеть или задайте MC_EMBEDDING_MODEL=fake"
        )
    if isinstance(exc, VADError):
        return f"Детектор речи недоступен ({exc})"
    if isinstance(exc, AudioDecodeError):
        return f"Не удалось прочитать аудио ({exc})"
    return INTERNAL


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]
