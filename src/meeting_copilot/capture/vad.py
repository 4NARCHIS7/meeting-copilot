"""Voice activity detection: the probability that a 32 ms window of audio holds speech.

Silero VAD (MIT, github.com/snakers4/silero-vad) is a 2 MB ONNX model that runs on the
onnxruntime the project already uses for embeddings. Its weights are neither in git nor in
the demo image: the first live session downloads one pinned file (the v6.3 release, by
commit) into ``data/models`` and every load checks its size and SHA-256 first.

``EnergyVAD`` stands in for it in tests and plumbing checks: loud windows count as speech.
It cannot tell speech from music or noise, so the server never uses it on its own.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from meeting_copilot.constants import SAMPLE_RATE

log = logging.getLogger("meeting_copilot.capture.vad")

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

Downloader = Callable[[str, Path], None]


class VADError(RuntimeError):
    pass


class VADStream(Protocol):
    """One audio stream's detector: it keeps state between windows, so one per channel."""

    def __call__(self, window: np.ndarray) -> float: ...


class VADModel(Protocol):
    name: str

    def stream(self) -> VADStream: ...


# ------------------------------------------------------------------------- Silero


def silero_path(models_dir: Path) -> Path:
    return models_dir / f"silero_vad-{SILERO_VERSION}.onnx"


def _check(data: bytes, where: str) -> None:
    if len(data) != SILERO_SIZE or hashlib.sha256(data).hexdigest() != SILERO_SHA256:
        raise VADError(
            f"{where} is not Silero VAD {SILERO_VERSION} (size or SHA-256 differs)."
            " Delete it to download the model again."
        )


def _download(url: str, target: Path) -> None:
    import httpx

    with httpx.stream("GET", url, timeout=60, follow_redirects=False) as response:
        response.raise_for_status()
        size = 0
        with target.open("wb") as out:
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > SILERO_SIZE:
                    raise VADError("the Silero VAD download is larger than the pinned file")
                out.write(chunk)


def ensure_silero(models_dir: Path, *, download: Downloader | None = None) -> Path:
    """The model file, downloaded (and checked) first if it is not there yet."""
    path = silero_path(models_dir)
    if path.exists():
        return path
    models_dir.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    log.info("downloading Silero VAD %s from %s", SILERO_VERSION, SILERO_URL)
    try:
        (download or _download)(SILERO_URL, part)
        _check(part.read_bytes(), "the download")
        part.replace(path)
    except VADError:
        raise
    except Exception as exc:
        raise VADError(f"cannot download Silero VAD {SILERO_VERSION}: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)
    return path


class SileroVAD:
    name = f"silero-{SILERO_VERSION}"

    def __init__(self, model: bytes):
        import onnxruntime as ort

        _check(model, "the Silero VAD model")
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
