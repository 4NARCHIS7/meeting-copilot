"""Speech-to-text engine interface shared by local (MLX) and, later, cloud engines."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    start: float  # seconds from the start of the track
    end: float
    text: str


class STTEngine(ABC):
    """Transcribes one mono 16 kHz float32 track.

    ``prompt`` is a glossary hint; engines with ``supports_prompt = False`` ignore it,
    and terminology is then fixed only by ``Glossary.apply`` after transcription.
    """

    name: str = "abstract"
    supports_prompt: bool = False

    def load(self) -> None:  # noqa: B027 - optional hook, engines without a model skip it
        """Load model weights ahead of time so the first transcription is not slower."""

    def unload(self) -> None:  # noqa: B027 - optional hook, engines without a model skip it
        """Release model memory; the next transcription loads the model again."""

    @abstractmethod
    def transcribe(
        self, samples: np.ndarray, *, language: str, prompt: str | None = None
    ) -> list[Segment]: ...


def release_mlx_memory() -> None:
    """Return freed MLX buffers to the system after a model is dropped."""
    import gc

    gc.collect()
    try:
        import mlx.core as mx
    except ImportError:
        return
    mx.clear_cache()


# Phrases Whisper is known to invent on silence or noise in Russian audio: they come from
# subtitle credits in its training data. A short segment containing one of them is dropped.
_HALLUCINATION_MARKERS = (
    "продолжение следует",
    "субтитры сделал",
    "субтитры создавал",
    "субтитры подготовил",
    "редактор субтитров",
    "корректор а.",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "dimatorzok",
)
_MAX_HALLUCINATION_WORDS = 8


def is_hallucination(text: str) -> bool:
    norm = re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()
    if not norm:
        return True
    if len(norm.split()) > _MAX_HALLUCINATION_WORDS:
        return False
    return any(marker in norm for marker in _HALLUCINATION_MARKERS)
