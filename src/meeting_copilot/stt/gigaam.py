"""GigaAM-v4 (Sber, MIT) through its official PyTorch package, on the CPU.

A Russian and English model trained to take both in one phrase, so no language is forced:
the ``language`` argument is not passed on. It has no prompt option, so ``supports_prompt``
is False and terms are corrected by ``Glossary.apply`` afterwards. The text comes from the
model's ``e2e`` head: punctuation, letter case and numbers in digits, like Whisper's.

The weights (about 490 MB) come from Sber's CDN on first use and are cached in
``~/.cache/gigaam``.

The model takes at most 30 s at once. Longer audio, and any audio whose times matter, is cut
at pauses found by GigaAM's own voice detector, the way its ``transcribe_longform`` does, but
from samples in memory: ``transcribe_longform`` reads a file through the ``ffmpeg`` command,
which this project does not require. That detector is a second PyTorch model, loaded only
when a file needs it: a live phrase is short and knows its own times (the live pipeline cuts
phrases with Silero VAD on ONNX), so a call never loads it.

PyTorch takes every core by default; a call also needs the CPU for the other channel, the
voice detection and the browser, so GigaAM gets at most TORCH_THREADS.
"""

from __future__ import annotations

import gc
import math
import os
import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from meeting_copilot.audio import SAMPLE_RATE
from meeting_copilot.stt.base import (
    Segment,
    StreamStep,
    STTEngine,
    extra_missing,
    weights_unavailable,
)

MODEL = "v4_rnnt"
TORCH_THREADS = 4  # at most; fewer on a machine with fewer cores
HEAD = "e2e"  # "raw" is lower case without punctuation
STREAM_CONTEXTS_MS = (160, 320, 640)  # look-ahead the streaming model was trained with

# transcribe_longform's defaults: pieces of speech closer than MERGE_GAP_S are joined,
# each piece keeps PAD_S of audio around it, and no piece is longer than the model takes.
MAX_PIECE_S = 29.0
MERGE_GAP_S = 0.7
PAD_S = 0.2
_MIN_AUDIO_S = 0.1  # shorter input has no word in it and is not worth a model call


def speech_pieces(
    speech: list[tuple[float, float]],
    total_s: float,
    *,
    max_piece_s: float = MAX_PIECE_S,
    merge_gap_s: float = MERGE_GAP_S,
    pad_s: float = PAD_S,
) -> list[tuple[float, float]]:
    """Group speech intervals (seconds) into pieces the model can take in one call.

    An interval longer than the limit (a monologue without a pause the detector saw) is cut
    into equal parts; then neighbours closer than ``merge_gap_s`` are joined while the piece
    stays within the limit. Every piece is padded on both sides, never beyond the audio.
    """
    limit = max_piece_s - 2 * pad_s
    parts: list[tuple[float, float]] = []
    for start, end in speech:
        n = max(1, math.ceil((end - start) / limit))
        step = (end - start) / n
        parts += [(start + i * step, start + (i + 1) * step) for i in range(n)]
    pieces: list[tuple[float, float]] = []
    for start, end in parts:
        if pieces and start - pieces[-1][1] <= merge_gap_s and end - pieces[-1][0] <= limit:
            pieces[-1] = (pieces[-1][0], end)
        else:
            pieces.append((start, end))
    return [(max(0.0, s - pad_s), min(total_s, e + pad_s)) for s, e in pieces]


class GigaAM(STTEngine):
    name = "gigaam"
    supports_prompt = False

    def __init__(self, model: str = MODEL):
        self.model_name = model
        self._model: Any = None  # gigaam's GigaAMDualASR, set by load()
        self._vad: Any = None  # gigaam's voice detector, for long audio and times: lazy

    def load(self) -> None:
        if self._model is not None:
            return
        try:  # imported lazily: torch is an optional extra
            import gigaam
            import torch
        except ImportError as exc:
            raise extra_missing(self.name, "gigaam") from exc
        set_threads = getattr(torch, "set_num_threads", None)
        if set_threads is not None:
            set_threads(min(TORCH_THREADS, os.cpu_count() or TORCH_THREADS))
        try:
            self._model = gigaam.load_model(self.model_name, fp16_encoder=False, device="cpu")
        except OSError as exc:  # urllib's URLError and HTTPError are OSErrors
            self._model = None
            raise weights_unavailable(
                self.name, f"GigaAM {self.model_name}", exc, source="Sber's CDN"
            ) from exc

    def _load_vad(self) -> Any:
        """GigaAM's voice detector, on the first audio that needs it."""
        if self._vad is None:
            import gigaam

            try:
                self._vad = gigaam.load_model("vad", device="cpu")
            except OSError as exc:
                raise weights_unavailable(
                    self.name, "GigaAM vad", exc, source="Sber's CDN"
                ) from exc
        return self._vad

    def unload(self) -> None:
        self._model = self._vad = None
        gc.collect()

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        language: str,  # noqa: ARG002 - STTEngine's signature; the model hears ru and en itself
        prompt: str | None = None,  # noqa: ARG002 - STTEngine's signature; no prompt support
        timestamps: bool = True,
    ) -> list[Segment]:
        self.load()
        import torch

        audio = np.array(samples, dtype=np.float32)  # a writable copy, as torch wants
        total_s = len(audio) / SAMPLE_RATE
        if total_s < _MIN_AUDIO_S:
            return []
        with torch.inference_mode():
            if total_s <= MAX_PIECE_S and not timestamps:
                pieces = [(0.0, total_s)]  # a live phrase: it knows its own times
            else:
                pieces = speech_pieces(self._speech(torch, audio, total_s), total_s)
            segments = []
            for start, end in pieces:
                piece = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
                text = self._decode(torch, piece).strip()
                if text:
                    segments.append(Segment(start, end, text))
        return segments

    def _speech(self, torch: Any, audio: np.ndarray, total_s: float) -> list[tuple[float, float]]:
        from gigaam.vad_utils import speech_timestamps

        vad = self._load_vad()
        probs = np.asarray(vad.speech_probs(torch.from_numpy(audio)), dtype=np.float32)
        return [(float(s), float(e)) for s, e in speech_timestamps(probs, vad.step_sec, total_s)]

    def _decode(self, torch: Any, piece: np.ndarray) -> str:
        wav = torch.from_numpy(piece)[None]
        length = torch.tensor([len(piece)])
        encoded, encoded_len = self._model.forward(wav, length)
        return str(self._model.decode(encoded, encoded_len)[HEAD][0])

    def stream(
        self,
        samples: np.ndarray,
        *,
        language: str,  # noqa: ARG002 - same as transcribe()
        chunk_s: float = 0.16,
        delay_ms: int = 320,
    ) -> Iterator[StreamStep]:
        """Feed the track in ``chunk_s`` pieces as fast as possible and time every step.

        Used by the benchmark, like ``NemotronMLX.stream``. ``delay_ms`` is the model's
        look-ahead: one of ``STREAM_CONTEXTS_MS``.
        """
        if delay_ms not in STREAM_CONTEXTS_MS:
            raise ValueError(f"GigaAM streams with a look-ahead of {STREAM_CONTEXTS_MS} ms")
        self.load()
        import torch
        from gigaam.streaming import GigaAMStreaming

        audio = np.array(samples, dtype=np.float32)
        session = GigaAMStreaming(self._model, future_context_ms=delay_ms)
        step = max(1, int(chunk_s * SAMPLE_RATE))
        for i in range(0, len(audio), step):
            t0 = time.perf_counter()
            out = session.transcribe_partial(torch.from_numpy(audio[i : i + step]))
            fed_s = min(i + step, len(audio)) / SAMPLE_RATE
            yield StreamStep(fed_s, time.perf_counter() - t0, out[HEAD].text)
        t0 = time.perf_counter()
        out = session.flush()
        yield StreamStep(len(audio) / SAMPLE_RATE, time.perf_counter() - t0, out[HEAD].text)
