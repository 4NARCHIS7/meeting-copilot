"""Speech-to-text engine interface shared by local (MLX) and, later, cloud engines."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np


class EngineUnavailableError(RuntimeError):
    """The engine cannot run here. ``code``: ``no_mlx`` (the MLX packages are missing),
    ``no_extra`` (another optional extra is missing) or ``no_weights`` (the weights cannot
    be fetched)."""

    def __init__(
        self, message: str, *, code: str, engine: str, repo: str = "", extra: str = ""
    ) -> None:
        super().__init__(message)
        self.code, self.engine, self.repo, self.extra = code, engine, repo, extra


def mlx_missing(engine: str) -> EngineUnavailableError:
    return EngineUnavailableError(
        f"{engine} runs only on Apple Silicon, with the MLX extra installed"
        " (uv sync --extra mlx). Elsewhere set MC_STT_ENGINE=fake to try the rest of the app.",
        code="no_mlx",
        engine=engine,
    )


def extra_missing(engine: str, extra: str) -> EngineUnavailableError:
    return EngineUnavailableError(
        f"{engine} needs the {extra} extra (uv sync --extra {extra})."
        " Without it set MC_STT_ENGINE=fake to try the rest of the app.",
        code="no_extra",
        engine=engine,
        extra=extra,
    )


def weights_unavailable(
    engine: str, repo: str, exc: Exception, *, source: str = "Hugging Face"
) -> EngineUnavailableError:
    return EngineUnavailableError(
        f"cannot get the {engine} weights ({repo}) from {source}: {type(exc).__name__}."
        " They are downloaded once and then cached; check the network connection.",
        code="no_weights",
        engine=engine,
        repo=repo,
    )


@dataclass(frozen=True)
class StreamStep:
    """One chunk of a benchmark's streaming run (see an engine's ``stream()``)."""

    audio_end_s: float  # how much audio had been fed when this step finished
    compute_s: float  # wall time spent feeding + decoding this chunk
    text: str  # new text produced by this step (may be empty)


@dataclass(frozen=True)
class Segment:
    start: float  # seconds from the start of the track
    end: float
    text: str


class STTEngine(ABC):
    """Transcribes one mono 16 kHz float32 track.

    ``prompt`` is a glossary hint; engines with ``supports_prompt = False`` ignore it,
    and terminology is then fixed only by ``Glossary.apply`` after transcription.
    ``timestamps=False``: a live phrase. Only the text matters (the phrase already knows
    where it is), so an engine may skip the work that makes segment times accurate; and
    the next phrase waits for this one, so an engine may skip retries that cost seconds.
    """

    name: str = "abstract"
    supports_prompt: bool = False
    runs_on_mlx: bool = False  # the benchmark reads MLX peak memory only for these

    def load(self) -> None:  # noqa: B027 - optional hook, engines without a model skip it
        """Load model weights ahead of time so the first transcription is not slower."""

    def unload(self) -> None:  # noqa: B027 - optional hook, engines without a model skip it
        """Release model memory; the next transcription loads the model again."""

    @abstractmethod
    def transcribe(
        self,
        samples: np.ndarray,
        *,
        language: str,
        prompt: str | None = None,
        timestamps: bool = True,
    ) -> list[Segment]: ...


class SerialSTT(STTEngine):
    """One engine shared by several threads (file uploads, live sessions).

    Every call runs on the engine's own thread, one at a time: MLX models are not made to
    run two transcriptions at once, and MLX binds a model's GPU stream to the thread that
    created it, so a model loaded in one thread fails in another ("There is no
    Stream(gpu, 1) in current thread"). Callers block until their call is done.
    """

    def __init__(self, engine: STTEngine):
        self.engine = engine
        self.name = engine.name
        self.supports_prompt = engine.supports_prompt
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"stt-{engine.name}")

    def load(self) -> None:
        self._thread.submit(self.engine.load).result()

    def unload(self) -> None:
        self._thread.submit(self.engine.unload).result()

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        language: str,
        prompt: str | None = None,
        timestamps: bool = True,
    ) -> list[Segment]:
        call = self._thread.submit(
            self.engine.transcribe,
            samples,
            language=language,
            prompt=prompt,
            timestamps=timestamps,
        )
        return call.result()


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
