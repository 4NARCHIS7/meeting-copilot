"""Where the speaker changes inside a phrase (ADR 0014).

A phrase ends at a pause, and people often answer without one: then two of them share a
phrase, and with it a line of the transcript and a label. pyannote's segmentation model (an
ONNX file of 6 MB) hears ten seconds at a time and says for every 17 ms which of up to three
people in them are speaking. It does not know who they are, only that it is another one:
telling voices apart over a whole call stays with ``speakers.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from meeting_copilot.constants import SAMPLE_RATE
from meeting_copilot.pinned import Downloader, PinnedModel

SEGMENTATION = PinnedModel(
    title="pyannote segmentation 3.0",
    filename="pyannote_segmentation_3_0.onnx",
    # MIT, huggingface.co/pyannote/segmentation-3.0, exported to ONNX by the author of
    # sherpa-onnx.
    url="https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/"
    "9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.onnx",
    size=5_992_913,
    sha256="220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    redirects=True,
)

MIN_TURN_S = 0.5  # who speaks for less («угу», a laugh) does not cut the phrase
REACH_S = 0.2  # how far from the model's answer the cut may move to miss a word

_WINDOW = 10 * SAMPLE_RATE  # what the model was trained on
_HOP = _WINDOW // 2
_FIRST, _STEP = 721, 270  # samples: the middle of the first frame, and from frame to frame
# The model's seven classes: nobody, one of three people, or two of them at once.
_CLASSES = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
_SPEAKS = np.array([[who in people for who in range(3)] for people in _CLASSES], dtype=np.float32)


@dataclass
class _Run:
    """One person speaking, from the first to the last frame (positions in samples)."""

    who: int
    first: int
    last: int


class Segmentation:
    def __init__(self, model: bytes):
        import onnxruntime as ort

        SEGMENTATION.check(model, "the segmentation model")
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 2  # speech-to-text has the other cores
        self._session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )

    @classmethod
    def load(cls, models_dir: Path, *, download: Downloader | None = None) -> Segmentation:
        model = cls(SEGMENTATION.ensure(models_dir, download=download).read_bytes())
        model.changes(np.zeros(SAMPLE_RATE, dtype=np.float32))  # the first run is the slowest
        return model

    def changes(self, samples: np.ndarray) -> list[int]:
        """The samples at which another person takes over, in order."""
        last = max(0, len(samples) - _WINDOW)
        starts = [*range(0, last, _HOP), last]
        found: list[int] = []
        for i, start in enumerate(starts):
            # Where windows overlap, each answers for its middle: it hears both sides there.
            since = start + _HOP // 2 if i else 0
            until = starts[i + 1] + _HOP // 2 if i + 1 < len(starts) else len(samples)
            runs = _runs(self._speaking(samples[start : start + _WINDOW]))
            cuts = [start + (a.last + b.first) // 2 for a, b in pairwise(runs)]
            found += [_quietest(samples, cut) for cut in cuts if since <= cut < until]
        return found

    def _speaking(self, samples: np.ndarray) -> np.ndarray:
        """(frames, 3): how surely each of three people speaks in each frame."""
        audio = np.zeros(_WINDOW, dtype=np.float32)
        audio[: len(samples)] = samples
        scores = self._session.run(None, {"x": audio[None, None]})[0][0]
        frames = max(0, (len(samples) - _FIRST + _STEP - 1) // _STEP)
        return (np.exp(scores) @ _SPEAKS)[:frames]


def _quietest(samples: np.ndarray, cut: int) -> int:
    """The quietest 40 ms near a cut, the closest of several: people who answer at once leave
    no pause to cut in, and half a word is nobody's."""
    half, reach = SAMPLE_RATE // 50, int(REACH_S * SAMPLE_RATE)
    places = range(cut - reach, cut + reach + 1, SAMPLE_RATE // 100)
    inside = [p for p in places if half <= p <= len(samples) - half]
    return min(
        inside,
        key=lambda p: (float(np.square(samples[p - half : p + half]).mean()), abs(p - cut)),
        default=cut,
    )


def _runs(speaking: np.ndarray) -> list[_Run]:
    """Who speaks when, one person at a time: the surest one where two do."""
    runs: list[_Run] = []
    for frame, who in enumerate(speaking.argmax(axis=1)):
        if speaking[frame, who] < 0.5:
            continue  # a pause belongs to nobody
        at = _FIRST + frame * _STEP
        if runs and runs[-1].who == who:
            runs[-1].last = at
        else:
            runs.append(_Run(int(who), at, at))
    # The shortest go first: taking one out may join its neighbours into one long run.
    while len(runs) > 1:
        shortest = min(runs, key=lambda r: r.last - r.first)
        if shortest.last - shortest.first >= MIN_TURN_S * SAMPLE_RATE:
            break
        runs.remove(shortest)
        joined: list[_Run] = []
        for run in runs:
            if joined and joined[-1].who == run.who:
                joined[-1].last = run.last
            else:
                joined.append(run)
        runs = joined
    return runs
