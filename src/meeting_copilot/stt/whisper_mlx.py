"""Whisper large-v3-turbo on Apple Silicon via mlx-whisper."""

from __future__ import annotations

import httpx2
import numpy as np

from meeting_copilot.stt.base import (
    Segment,
    STTEngine,
    is_hallucination,
    mlx_missing,
    release_mlx_memory,
    weights_unavailable,
)

DEFAULT_REPO = "mlx-community/whisper-large-v3-turbo"

# A live phrase's decoding budget (see live_decoding): tokens per second of audio, plus a
# margin, never more than Whisper samples per 30 s window anyway.
LIVE_TOKENS_PER_S = 12
LIVE_TOKENS_EXTRA = 24
WINDOW_TOKENS = 224


def live_decoding(n_samples: int) -> dict[str, object]:
    """Decoding options for a live phrase: one pass, and a stop for a runaway one.

    When a pass looks doubtful (a low average log-probability, or text so repetitive it
    compresses too well), Whisper by default decodes the window again at temperatures
    0.2 to 1.0, the encoder included: up to six passes. On a few seconds of mumbling that
    took 3-7 s, and the next phrase waited the whole time (ADR 0006). A live phrase is
    decoded once, at temperature 0. A repetition loop, which the retries were there to
    escape, is cut by the token budget instead: about 12 tokens per second of audio is far
    more than Russian speech needs. Recordings (``timestamps=True``) keep the defaults.
    """
    seconds = n_samples / 16_000
    budget = round(seconds * LIVE_TOKENS_PER_S) + LIVE_TOKENS_EXTRA
    return {"temperature": 0.0, "sample_len": min(WINDOW_TOKENS, budget)}


class WhisperMLX(STTEngine):
    name = "whisper-mlx"
    supports_prompt = True  # glossary goes into Whisper's initial_prompt
    runs_on_mlx = True

    def __init__(self, repo: str = DEFAULT_REPO):
        self.repo = repo
        self._transcribe = None

    def load(self) -> None:
        self._load()

    def _load(self):
        if self._transcribe is None:
            try:  # imported lazily: the packages exist only on Apple Silicon
                import mlx.core as mx
                import mlx_whisper
                from mlx_whisper.transcribe import ModelHolder
            except ImportError as exc:
                raise mlx_missing(self.name) from exc

            # Fill the same model cache transcribe() reads (fp16 is its default dtype),
            # so the weights are loaded once, not once here and again on first use.
            try:
                ModelHolder.get_model(self.repo, mx.float16)
            except (httpx2.HTTPError, OSError) as exc:
                raise weights_unavailable(self.name, self.repo, exc) from exc
            self._transcribe = mlx_whisper.transcribe
        return self._transcribe

    def unload(self) -> None:
        if self._transcribe is not None:
            from mlx_whisper.transcribe import ModelHolder

            ModelHolder.model = None
            ModelHolder.model_path = None
            self._transcribe = None
            release_mlx_memory()

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        language: str,
        prompt: str | None = None,
        timestamps: bool = True,
    ) -> list[Segment]:
        live = {} if timestamps else live_decoding(len(samples))
        result = self._load()(
            samples.astype(np.float32, copy=False),
            path_or_hf_repo=self.repo,
            language=language.split("-")[0],  # Whisper takes "ru", not "ru-RU"
            initial_prompt=prompt,
            # Feeding the previous window's text back in is the main source of runaway
            # repetitions and invented phrases on long recordings; turn it off.
            condition_on_previous_text=False,
            # Segment-level times are unreliable after silence: a reply that starts at 4.5 s
            # in an otherwise silent track comes back as starting at 0.0. In a two-track call
            # each track is mostly silence, so without word alignment "me" and "them" would
            # interleave in the wrong order. Word timestamps cost extra compute (see bench),
            # so a live phrase, which knows its own times, goes without them.
            word_timestamps=timestamps,
            verbose=None,
            **live,
        )
        segments = []
        for seg in result.get("segments", []):
            text = str(seg.get("text", "")).strip()
            if is_hallucination(text):
                continue
            words = seg.get("words") or []
            start = float(words[0]["start"]) if words else float(seg["start"])
            end = float(words[-1]["end"]) if words else float(seg["end"])
            segments.append(Segment(start, max(start, end), text))
        return segments
