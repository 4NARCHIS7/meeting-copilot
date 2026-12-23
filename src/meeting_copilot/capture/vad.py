"""Voice activity detection: the probability that a 32 ms window of audio holds speech.

Silero VAD (MIT, github.com/snakers4/silero-vad) is a 2 MB ONNX model that runs on the
onnxruntime the project already uses for embeddings. The first live session downloads its
one pinned file (the v6.3 release, by commit; ``pinned``).

``EnergyVAD`` stands in for it in tests and plumbing checks: loud windows count as speech.
It cannot tell speech from music or noise, so the server never uses it on its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from meeting_copilot.constants import SAMPLE_RATE
from meeting_copilot.pinned import Downloader, ModelFileError, PinnedModel

WINDOW = 512  # samples per decision: 32 ms at 16 kHz, the only window Silero takes
_CONTEXT = 64  # Silero also sees the last 64 samples of the previous window

SILERO_VERSION = "v6.3"
SILERO_COMMIT = "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01"  # tag v6.3
SILERO_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    f"{SILERO_COMMIT}/src/silero_vad/data/silero_vad.onnx"
)
SILERO_SIZE = 2_204_103
SILERO_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


class VADError(ModelFileError):
    pass


class VADStream(Protocol):
    """One audio stream's detector: it keeps state between windows, so one per channel."""

    def __call__(self, window: np.ndarray) -> float: ...


class VADModel(Protocol):
    name: str

    def stream(self) -> VADStream: ...


# ------------------------------------------------------------------------- Silero


def _silero() -> PinnedModel:
    title, name = f"Silero VAD {SILERO_VERSION}", f"silero_vad-{SILERO_VERSION}.onnx"
    return PinnedModel(title, name, SILERO_URL, SILERO_SIZE, SILERO_SHA256, error=VADError)


def silero_path(models_dir: Path) -> Path:
    return models_dir / _silero().filename


def ensure_silero(models_dir: Path, *, download: Downloader | None = None) -> Path:
    """The model file, downloaded (and checked) first if it is not there yet."""
    return _silero().ensure(models_dir, download=download)


class SileroVAD:
    name = f"silero-{SILERO_VERSION}"

    def __init__(self, model: bytes):
        import onnxruntime as ort

        _silero().check(model, "the Silero VAD model")
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        # One session for every stream: InferenceSession.run is thread-safe, and each
        # stream passes its own state in.
        self._session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )

    @classmethod
    def load(cls, models_dir: Path, *, download: Downloader | None = None) -> SileroVAD:
        # The bytes that are checked are the bytes that are loaded.
        return cls(ensure_silero(models_dir, download=download).read_bytes())

    def stream(self) -> VADStream:
        return _SileroStream(self._session)


class _SileroStream:
    def __init__(self, session):
        self._session = session
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)
        self._rate = np.array(SAMPLE_RATE, dtype=np.int64)

    def __call__(self, window: np.ndarray) -> float:
        x = np.concatenate(
            [self._context, window.astype(np.float32, copy=False).reshape(1, WINDOW)], axis=1
        )
        prob, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": self._rate}
        )
        self._context = x[:, -_CONTEXT:]
        return float(prob[0, 0])


# ------------------------------------------------------------------------- energy


class EnergyVAD:
    """Loud = speech: for tests and offline plumbing checks, never for real calls."""

    name = "energy"

    def __init__(self, threshold_db: float = -35.0):
        self.threshold_db = threshold_db

    def stream(self) -> VADStream:
        def probability(window: np.ndarray) -> float:
            rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
            return 1.0 if 20 * np.log10(max(rms, 1e-10)) > self.threshold_db else 0.0

        return probability
