"""Cutting one channel's audio into phrases as it arrives.

The VAD scores every 32 ms window. A phrase starts at the first speech window (plus
``pad_s`` of audio before it, so the first syllable is not clipped) and ends after
``min_silence_s`` of silence (keeping ``pad_s`` after the last speech) or, in a long
monologue, at ``max_phrase_s``. While it lasts, a draft (``final=False``) is handed out
every ``partial_every_s``, so the transcript moves while the person is still talking.

Two thresholds make a hysteresis: a phrase starts at ``threshold`` but only windows below
``neg_threshold`` count as silence, so a soft syllable does not end it.

Times are sample positions from the start of the channel. Everything is decided per
window, so the result does not depend on how the audio was split into frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from meeting_copilot.capture.vad import SAMPLE_RATE, WINDOW, VADStream


@dataclass(frozen=True)
class CutterConfig:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_silence_s: float = 0.6
    max_phrase_s: float = 15.0
    min_speech_s: float = 0.25  # shorter bursts (a click, a cough) are dropped
    pad_s: float = 0.2
    partial_every_s: float = 2.0


@dataclass(frozen=True)
class PhraseAudio:
    key: int  # phrase number within the channel; a draft and its final share it
    start: int  # first sample, from the start of the channel
    samples: np.ndarray  # float32, 16 kHz mono
    final: bool
    speech_end: int  # sample after the last window with speech

    @property
    def t_start(self) -> float:
        return self.start / SAMPLE_RATE

    @property
    def t_end(self) -> float:
        return (self.start + len(self.samples)) / SAMPLE_RATE


def _windows(seconds: float) -> int:
    return max(1, round(seconds * SAMPLE_RATE / WINDOW))


class PhraseCutter:
    def __init__(self, vad: VADStream, config: CutterConfig | None = None):
        self.vad = vad
        self.config = c = config or CutterConfig()
        self._pad = _windows(c.pad_s)
        self._min_silence = _windows(c.min_silence_s)
        self._max_phrase = _windows(c.max_phrase_s)
        self._min_speech = _windows(c.min_speech_s)
        self._partial_every = _windows(c.partial_every_s)
        self._tail = np.zeros(0, dtype=np.float32)  # less than one window, waiting for more
        self._pos = 0  # sample position of the next window
        self._before: deque[np.ndarray] = deque(maxlen=self._pad)  # windows before a phrase
        self._key = 0
        self._phrase: list[np.ndarray] | None = None
        self._start = 0
        self._speech_start = 0
        self._speech_end = 0
        self._silence = 0  # windows of silence at the end of the phrase
        self._last_draft = 0  # phrase length (windows) at the last draft

    def feed(self, samples: np.ndarray) -> list[PhraseAudio]:
        audio = np.concatenate([self._tail, samples.astype(np.float32, copy=False)])
        whole = len(audio) // WINDOW * WINDOW
        self._tail = audio[whole:]
        out: list[PhraseAudio] = []
        for i in range(0, whole, WINDOW):
            phrase = self._step(audio[i : i + WINDOW])
            if phrase is not None:
                out.append(phrase)
        return out

    def flush(self) -> list[PhraseAudio]:
        """The end of the stream: the phrase in progress, if any, becomes final."""
        if self._phrase is None:
            return []
        self._phrase.append(self._tail)
        self._tail = np.zeros(0, dtype=np.float32)
        phrase = self._close(self._speech_end + self._pad * WINDOW)
        return [phrase] if phrase is not None else []

    # ------------------------------------------------------------------ internals

    def _step(self, window: np.ndarray) -> PhraseAudio | None:
        c = self.config
        prob = self.vad(window)
        pos, self._pos = self._pos, self._pos + WINDOW
        if self._phrase is None:
            if prob < c.threshold:
                self._before.append(window)
                return None
            self._phrase = [*self._before, window]
            self._start = pos - len(self._before) * WINDOW
            self._before.clear()
            self._speech_start, self._speech_end = pos, pos + WINDOW
            self._silence = self._last_draft = 0
            return None

        self._phrase.append(window)
        if prob >= c.threshold or (prob >= c.neg_threshold and not self._silence):
            self._silence = 0
            self._speech_end = pos + WINDOW
        else:
            self._silence += 1
        length = len(self._phrase)
        if self._silence >= self._min_silence:
            return self._close(self._speech_end + self._pad * WINDOW)
        if length >= self._max_phrase:
            # A monologue: cut here and go on with a new phrase from the next window.
            phrase = self._close(self._pos)
            self._phrase = []
            self._start = self._speech_start = self._speech_end = self._pos
            self._silence = self._last_draft = 0
            return phrase
        if length - self._last_draft >= self._partial_every:
            self._last_draft = length
            return self._emit(final=False, end=self._pos)
        return None

    def _emit(self, *, final: bool, end: int) -> PhraseAudio:
        audio = np.concatenate(self._phrase) if self._phrase else np.zeros(0, np.float32)
        audio = audio[: max(0, end - self._start)]
        speech_end = min(self._speech_end, self._start + len(audio))
        return PhraseAudio(self._key, self._start, audio, final, speech_end)

    def _close(self, end: int) -> PhraseAudio | None:
        """End the phrase; None when it held too little speech to be worth transcribing."""
        speech = self._speech_end - self._speech_start
        phrase = self._emit(final=True, end=end) if speech >= self._min_speech * WINDOW else None
        if phrase is not None:
            self._key += 1
        else:
            # Dropped: if a draft of it was handed out, its final still has to come.
            if self._last_draft:
                phrase = PhraseAudio(self._key, self._start, np.zeros(0, np.float32), True, 0)
                self._key += 1
        # Silence after the phrase becomes the padding of the next one.
        kept = self._phrase[-self._pad :] if self._phrase and self._silence else []
        self._before = deque(kept, maxlen=self._pad)
        self._phrase = None
        self._silence = self._last_draft = 0
        return phrase
