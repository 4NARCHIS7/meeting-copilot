"""Who is speaking: the voices inside one channel told apart (ADR 0013).

A call's audio is one channel, so everyone on the other side would be «Собеседник». Here
each phrase becomes a vector of 512 numbers that describes the voice (CAM++, an ONNX model of
29 MB), and phrases with alike vectors are one speaker: «Собеседник 1», «Собеседник 2»…

Two phrases of one person are never quite alike, and the shorter they are the less so: the
words themselves get in the way. On meetings of the AMI corpus the cosine between two phrases
of one speaker follows 1 / sqrt((1 + k/a)(1 + k/b)) for phrases of a and b seconds, from 0.46
at a second each to 0.86 above seven, while the cosine between different people does not
depend on the length. So ``likeness`` divides that factor out: 1 means one person whatever
the lengths, and how far below 1 is still the same person depends on how much was heard. A
threshold on the plain cosine cannot do this: the value that suits long reports finds dozens
of speakers in a lively talk of four.

A voice is numbered only once it said enough (``CONFIRM_S``), and only when there are two of
them: a cough or a noise is nobody, and in a talk of two «Собеседник» needs no number. So the
labels of earlier phrases may change as more is heard: ``labels`` gives all of them each time.

The vectors live in memory until the call ends and are never stored: a voice print is
biometric data, the transcript is not.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np

from meeting_copilot.constants import SAMPLE_RATE
from meeting_copilot.pinned import Downloader, PinnedModel
from meeting_copilot.turns import Segmentation

log = logging.getLogger("meeting_copilot.speakers")

# Measured on six AMI meetings and checked on six others and a Russian standup (ADR 0013).
NOISE_S = 1.6  # k above: a phrase this long is as much "these words" as "this voice"
SPREAD = 0.8  # how far below 1 the likeness of one person falls, per 1/sqrt(second)
MIN_LIKENESS = 0.5  # and it never falls below this; less is somebody else
NEW_VOICE_S = 1.5  # a phrase with less speech never starts a new voice
CONFIRM_S = 5.0  # a voice gets its number after this much speech
ONE_VOICE = 0.8  # both sides of a change of speaker this alike: there was none
PART_S = 2.5  # a phrase is compared with itself in parts this long: is it one person?

PADDING_S = 0.4  # silence a phrase carries around its speech (both speech-to-text paths)
MIN_AUDIO_S = 0.3  # less audio than this describes no voice


# ------------------------------------------------------------------------- the model

CAMPPLUS = PinnedModel(
    title="CAM++ (3D-Speaker, VoxCeleb)",
    filename="campplus_voxceleb_16k.onnx",
    # Apache-2.0, github.com/modelscope/3D-Speaker, exported to ONNX by the sherpa-onnx
    # project ("recongition" is how its release is spelled).
    url="https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    size=29_596_979,
    sha256="98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5",
    redirects=True,
)


class SpeakerModel(Protocol):
    name: str

    def embed(self, samples: np.ndarray) -> np.ndarray:
        """The voice in 16 kHz mono audio, as a vector of length 1."""
        ...

    def changes(self, samples: np.ndarray) -> list[int]:
        """The samples at which another person takes over, in order."""
        ...


class CamPlusPlus:
    name = "campplus"

    def __init__(self, model: bytes):
        import onnxruntime as ort

        CAMPPLUS.check(model, "the voice model")
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 2  # speech-to-text has the other cores
        self._session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )

    @classmethod
    def load(cls, models_dir: Path, *, download: Downloader | None = None) -> CamPlusPlus:
        model = cls(CAMPPLUS.ensure(models_dir, download=download).read_bytes())
        # The first run takes longer than the rest: not on a call's first phrase.
        model.embed(np.zeros(SAMPLE_RATE, dtype=np.float32))
        return model

    def embed(self, samples: np.ndarray) -> np.ndarray:
        features = fbank(samples)
        features -= features.mean(axis=0)
        vector = self._session.run(None, {"x": features[None]})[0][0]
        return vector / (np.linalg.norm(vector) + 1e-9)


@dataclass(frozen=True)
class CallVoices:
    """Both models a call needs: whose voice it is, and where another one takes over."""

    voice: CamPlusPlus
    turns: Segmentation | None  # None: a phrase is never cut, as if nobody interrupted
    name = "campplus"

    @classmethod
    def load(cls, models_dir: Path) -> CallVoices:
        voice = CamPlusPlus.load(models_dir)
        try:
            return cls(voice, Segmentation.load(models_dir))
        except Exception:
            log.warning("phrases of two people will not be cut in two: no model", exc_info=True)
            return cls(voice, None)

    def embed(self, samples: np.ndarray) -> np.ndarray:
        return self.voice.embed(samples)

    def changes(self, samples: np.ndarray) -> list[int]:
        return self.turns.changes(samples) if self.turns else []


def load_speakers(data_dir: Path) -> SpeakerModel | None:
    """The voice models, or None with the reason in the log: a transcript that does not tell
    people apart is better than none."""
    try:
        return CallVoices.load(data_dir / "models")
    except Exception:
        log.warning("speakers will not be told apart: no voice model", exc_info=True)
        return None


# What the model hears: Kaldi's log mel filterbank, 80 bands, a 25 ms frame every 10 ms.
_FRAME, _SHIFT, _FFT, _BANDS = 400, 160, 512, 80
_PREEMPHASIS = 0.97


def _mel(hz: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log1p(hz / 700.0)


def _filters() -> np.ndarray:
    edges = np.linspace(_mel(np.array(20.0)), _mel(np.array(SAMPLE_RATE / 2)), _BANDS + 2)
    bins = _mel(np.arange(_FFT // 2) * SAMPLE_RATE / _FFT)
    low, mid, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((bins - low) / (mid - low), (high - bins) / (high - mid)))


_FILTERS = _filters().T
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_FRAME) / (_FRAME - 1))) ** 0.85  # "povey"


def fbank(samples: np.ndarray) -> np.ndarray:
    """(frames, 80), float32. Audio shorter than one frame is padded with silence."""
    audio = np.asarray(samples, dtype=np.float64)
    if len(audio) < _FRAME:
        audio = np.pad(audio, (0, _FRAME - len(audio)))
    frames = np.lib.stride_tricks.sliding_window_view(audio, _FRAME)[::_SHIFT]
    frames = frames - frames.mean(axis=1, keepdims=True)
    first = frames[:, :1] * (1 - _PREEMPHASIS)
    frames = np.concatenate([first, frames[:, 1:] - _PREEMPHASIS * frames[:, :-1]], axis=1)
    power = np.abs(np.fft.rfft(frames * _WINDOW, _FFT)[:, : _FFT // 2]) ** 2
    return np.log(np.maximum(power @ _FILTERS, np.finfo(np.float32).eps)).astype(np.float32)


# ------------------------------------------------------------------------- the voices


@dataclass(frozen=True, eq=False)
class Heard:
    """What is known of a voice: from one phrase, or from all of a speaker's so far."""

    vector: np.ndarray  # the phrases' vectors added up, each times its seconds of speech
    seconds: float

    def __add__(self, other: Heard) -> Heard:
        return Heard(self.vector + other.vector, self.seconds + other.seconds)


class Part(NamedTuple):
    """What one person says in a phrase: from ``start`` to ``end``, in samples."""

    start: int
    end: int
    heard: Heard | None  # if the voice model already ran on it


def likeness(a: Heard, b: Heard) -> float:
    """About 1 for one person, whatever the lengths; mostly under 0.5 for two."""
    norms = float(np.linalg.norm(a.vector) * np.linalg.norm(b.vector))
    if not norms:
        return 0.0
    correction = math.sqrt((1 + NOISE_S / a.seconds) * (1 + NOISE_S / b.seconds))
    return float(a.vector @ b.vector) / norms * correction


def _needed(a: Heard, b: Heard) -> float:
    """The likeness from which both are one person: the more was heard, the closer to 1."""
    return max(MIN_LIKENESS, 1 - SPREAD * math.sqrt(1 / a.seconds + 1 / b.seconds))


def same_voice(a: Heard, b: Heard) -> bool:
    return likeness(a, b) >= _needed(a, b)


@dataclass(eq=False)  # a voice is itself, whatever was heard of it
class _Voice:
    heard: Heard
    number: int | None = None  # given at CONFIRM_S, kept from then on


class Voices:
    """The speakers of one channel, found as their phrases come (in the order spoken).
    Used by one thread at a time."""

    def __init__(self, model: SpeakerModel):
        self.model = model
        self._voices: list[_Voice] = []  # in the order they were first heard
        self._said_by: dict[int, _Voice | None] = {}  # phrase id -> its voice
        self._numbers = 0

    def hear(self, samples: np.ndarray) -> Heard | None:
        """The model's run on one phrase (tens of milliseconds); None: too short."""
        if len(samples) < MIN_AUDIO_S * SAMPLE_RATE:
            return None
        seconds = max(0.1, len(samples) / SAMPLE_RATE - PADDING_S)
        return Heard(self.model.embed(samples) * seconds, seconds)

    def turns(self, samples: np.ndarray) -> list[Part]:
        """A phrase cut where another person takes over. One part: one person, or nobody
        can tell."""
        least = int(MIN_AUDIO_S * SAMPLE_RATE)
        spans: list[tuple[int, int]] = []
        start = 0
        for end in [*self.model.changes(samples), len(samples)]:
            if end - start < least and end < len(samples):
                continue
            spans.append((start, end))
            start = end
        if len(spans) < 2:
            return [Part(0, len(samples), None)]
        parts: list[Part] = []
        for start, end in spans:
            part = Part(start, end, self.hear(samples[start:end]))
            if parts and _alike(parts[-1].heard, part.heard):
                # No cut between them, whatever the segmentation model heard.
                since = parts.pop().start
                part = Part(since, end, self.hear(samples[since:end]))
            parts.append(part)
        return parts

    def add(self, phrase: int, samples: np.ndarray, heard: Heard | None = None) -> None:
        """The next phrase. ``heard``: from ``hear`` on the same samples, if already run."""
        heard = heard or self.hear(samples)
        if heard is None:
            self._said_by[phrase] = None
            return
        voice = self._closest(heard, self._voices)
        if voice is None or not same_voice(heard, voice.heard):
            if heard.seconds < NEW_VOICE_S or not self._one_person(samples):
                # Too short to trust, or two people in one phrase: it goes to the closest
                # voice there is, if any is close, and teaches it nothing.
                near = voice is not None and likeness(heard, voice.heard) >= MIN_LIKENESS
                self._said_by[phrase] = voice if near else None
                return
            voice = _Voice(Heard(np.zeros_like(heard.vector), 0.0))
            self._voices.append(voice)
        self._said_by[phrase] = voice
        voice.heard += heard
        voice = self._join_alike(voice)
        if voice.number is None and voice.heard.seconds >= CONFIRM_S:
            self._numbers += 1
            voice.number = self._numbers

    def labels(self) -> dict[int, str | None]:
        """Every phrase's speaker as it looks now: "1", "2"…, None for a voice not known
        well enough, and for all of them while there is one voice only."""
        several = len(self._known()) > 1
        return {
            phrase: str(voice.number) if several and voice and voice.number else None
            for phrase, voice in self._said_by.items()
        }

    def guess(self, heard: Heard) -> str | None:
        """Who is speaking in a phrase that is not over yet; it is not remembered."""
        known = self._known()
        voice = self._closest(heard, known) if len(known) > 1 else None
        return str(voice.number) if voice and same_voice(heard, voice.heard) else None

    @property
    def count(self) -> int:
        return len(self._known())

    def _known(self) -> list[_Voice]:
        return [v for v in self._voices if v.number is not None]

    @staticmethod
    def _closest(heard: Heard, voices: list[_Voice]) -> _Voice | None:
        return max(voices, key=lambda v: likeness(heard, v.heard), default=None)

    def _one_person(self, samples: np.ndarray) -> bool:
        """Do the parts of a phrase sound alike, wherever it is cut in two? A phrase in
        which the speaker changes is a mix that resembles neither, not a third person."""
        parts = max(1, round((len(samples) / SAMPLE_RATE - PADDING_S) / PART_S))
        if parts == 1:
            return True
        heard = [h for part in np.array_split(samples, parts) if (h := self.hear(part))]
        return all(same_voice(_sum(heard[:cut]), _sum(heard[cut:])) for cut in range(1, len(heard)))

    def _join_alike(self, voice: _Voice) -> _Voice:
        """One person may start as two voices; what they said later shows it."""
        while True:
            others = [v for v in self._voices if v is not voice]
            twin = self._closest(voice.heard, others)
            if twin is None or not same_voice(voice.heard, twin.heard):
                return voice
            first, second = sorted((voice, twin), key=self._voices.index)
            first.heard += second.heard
            first.number = min((n for n in (first.number, second.number) if n), default=None)
            self._voices.remove(second)
            for phrase, who in self._said_by.items():
                if who is second:
                    self._said_by[phrase] = first
            voice = first


def _alike(one: Heard | None, other: Heard | None) -> bool:
    """Is there no reason to cut between them? Too short to hear a voice in: none."""
    return one is None or other is None or likeness(one, other) >= ONE_VOICE


def _sum(heard: list[Heard]) -> Heard:
    total = heard[0]
    for h in heard[1:]:
        total += h
    return total
