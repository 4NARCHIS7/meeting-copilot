"""NVIDIA Nemotron 3.5 ASR Streaming 0.6B on Apple Silicon via mlx-audio.

The MLX port has no vocabulary / boosting option, so ``supports_prompt`` is False:
terminology is corrected afterwards by ``Glossary.apply``.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx2
import numpy as np

from meeting_copilot.audio import SAMPLE_RATE
from meeting_copilot.stt.base import (
    Segment,
    STTEngine,
    mlx_missing,
    release_mlx_memory,
    weights_unavailable,
)

DEFAULT_REPO = "mlx-community/nemotron-3.5-asr-streaming-0.6b"


@dataclass(frozen=True)
class StreamStep:
    audio_end_s: float  # how much audio had been fed when this step finished
    compute_s: float  # wall time spent feeding + decoding this chunk
    text: str  # new text produced by this step (may be empty)


class NemotronMLX(STTEngine):
    name = "nemotron-mlx"
    supports_prompt = False

    def __init__(self, repo: str = DEFAULT_REPO):
        self.repo = repo
        self._model: Any = None  # mlx-audio's model, set by load()

    def load(self) -> None:
        if self._model is None:
            try:
                from mlx_audio.stt import load  # Apple Silicon only, imported lazily
            except ImportError as exc:
                raise mlx_missing(self.name) from exc
            try:
                self._model = load(self.repo)
            except (httpx2.HTTPError, OSError) as exc:
                raise weights_unavailable(self.name, self.repo, exc) from exc

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            release_mlx_memory()

    def locale(self, language: str) -> str:
        """Map "ru" to the model's own key ("ru-RU"); raises if the model lacks the language."""
        self.load()
        keys = sorted(self._model.prompt_dictionary)
        if language in keys:
            return language
        matches = [k for k in keys if k.lower().startswith(language.lower() + "-")]
        if len(matches) != 1:
            raise ValueError(f"Language {language!r} not supported by {self.repo}: {keys}")
        return matches[0]

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        language: str,
        prompt: str | None = None,  # noqa: ARG002 - STTEngine's signature; no prompt support
        timestamps: bool = True,  # noqa: ARG002 - sentence times come for free here
    ) -> list[Segment]:
        self.load()  # first: on a machine without MLX it says so instead of ImportError
        import mlx.core as mx

        result = self._model.generate(
            mx.array(samples.astype(np.float32, copy=False)), language=self.locale(language)
        )
        segments = []
        for sentence in getattr(result, "sentences", None) or []:
            text = str(sentence.text).strip()
            if text:
                segments.append(Segment(float(sentence.start), float(sentence.end), text))
        if not segments and str(result.text).strip():
            # No sentence timing returned: keep the text as one segment over the whole track.
            segments.append(Segment(0.0, len(samples) / SAMPLE_RATE, str(result.text).strip()))
        return segments

    def stream(
        self,
        samples: np.ndarray,
        *,
        language: str,
        chunk_s: float = 0.16,
        delay_ms: int = 320,
    ) -> Iterator[StreamStep]:
        """Feed the track in ``chunk_s`` pieces as fast as possible and time every step.

        Used by the benchmark: if ``compute_s`` stays below ``chunk_s`` the model keeps up
        with real time, and the visible lag of live text is about ``delay_ms`` + compute.
        """
        self.load()
        session = self._model.create_streaming_session(
            language=self.locale(language), transcription_delay_ms=delay_ms
        )
        step = max(1, int(chunk_s * SAMPLE_RATE))
        for i in range(0, len(samples), step):
            t0 = time.perf_counter()
            session.feed(samples[i : i + step].astype(np.float32, copy=False))
            text = "".join(session.step(max_decode_tokens=64))
            fed_s = min(i + step, len(samples)) / SAMPLE_RATE
            yield StreamStep(fed_s, time.perf_counter() - t0, text)
        session.close()
        t0 = time.perf_counter()
        tail = []
        while not session.done:
            tail.extend(session.step(max_decode_tokens=64))
        yield StreamStep(len(samples) / SAMPLE_RATE, time.perf_counter() - t0, "".join(tail))
