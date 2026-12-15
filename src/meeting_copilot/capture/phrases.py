"""Cutting one channel's audio into phrases as it arrives.

The VAD scores every 32 ms window. A phrase starts at the first speech window (plus
``pad_s`` of audio before it, so the first syllable is not clipped) and ends after
``min_silence_s`` of silence (keeping ``pad_s`` after the last speech). A phrase longer
than ``soft_phrase_s`` ends at its first pause longer than ``pad_s``, which is much
shorter: a breath between sentences, and a long phrase gets no longer than it has to. A
monologue with no such pause is cut at ``max_phrase_s``, in the quietest moment of its
last ``cut_search_s``, so no word is split in two; with not even a gap between words
there, at the next gap, ``cut_search_s`` later at the latest. That cut is the slow way:
it comes up to ``cut_search_s`` after the speech it ends, and its audio matches no draft. While a
phrase lasts, a draft (``final=False``) is handed out every ``partial_every_s``, so the
transcript moves while the person is still talking.

A phrase's final audio ends ``pad_s`` after its last speech, so it is all there long before
``min_silence_s`` confirms the end. At that moment a *settled* draft is handed out: exactly
the final's audio if the person stays silent. It is transcribed while the silence is being
confirmed, and its text becomes the final's (issue #4: the wait for the end of a phrase
and the transcription overlap instead of adding up). No cadence draft is handed out during
a silence: it would hold the speech engine just when the final needs it (audit P3).

A monologue's final comes at ``max_phrase_s`` for sure, so no cadence draft is handed out
in the last ``partial_every_s`` before it either: a draft of nearly the whole phrase would
still be transcribing when the final arrives, and the final would wait for it. A long
phrase ending at a pause ends one window after its settled draft, so the final is that
audio and takes its text, at the limit too.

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
    soft_phrase_s: float = 10.0  # from here on a short pause (over pad_s) ends a phrase
    cut_search_s: float = 3.0  # how far back a monologue's cut looks for a breath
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
    settled: bool = False  # a draft holding exactly the final's audio (see the module doc)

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
        self._soft_phrase = _windows(c.soft_phrase_s)
        self._cut_search = _windows(c.cut_search_s)
        self._min_speech = _windows(c.min_speech_s)
        self._partial_every = _windows(c.partial_every_s)
        self._tail = np.zeros(0, dtype=np.float32)  # less than one window, waiting for more
        self._pos = 0  # sample position of the next window
        self._before: deque[np.ndarray] = deque(maxlen=self._pad)  # windows before a phrase
        self._key = 0
        self._phrase: list[np.ndarray] | None = None
        self._probs: list[float] = []  # the VAD score of each window of the phrase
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
            self._probs = [0.0] * len(self._before) + [prob]
            self._start = pos - len(self._before) * WINDOW
            self._before.clear()
            self._speech_start, self._speech_end = pos, pos + WINDOW
            self._silence = self._last_draft = 0
            return None

        self._phrase.append(window)
        self._probs.append(prob)
        if prob >= c.threshold or (prob >= c.neg_threshold and not self._silence):
            self._silence = 0
            self._speech_end = pos + WINDOW
        else:
            self._silence += 1
        length = len(self._phrase)
        if self._silence >= self._min_silence:
            return self._close(self._speech_end + self._pad * WINDOW)
        if self._silence == self._pad < self._min_silence and self._enough_speech():
            self._last_draft = length
            return self._emit(final=False, end=self._speech_end + self._pad * WINDOW, settled=True)
        if self._silence > self._pad and length >= self._soft_phrase:
            # A long phrase ends at its first pause, where its settled draft is already out.
            return self._close(self._speech_end + self._pad * WINDOW)
        if length >= self._max_phrase:
            if self._quietest() is None and length < self._max_phrase + self._cut_search:
                return None  # no gap between words lately: wait for the next one
            return self._cut_monologue()
        if (
            not self._silence
            and length - self._last_draft >= self._partial_every
            and self._max_phrase - length >= self._partial_every  # the cut is not this close
        ):
            self._last_draft = length
            return self._emit(final=False, end=self._pos)
        return None

    def _enough_speech(self) -> bool:
        return self._speech_end - self._speech_start >= self._min_speech * WINDOW

    def _quietest(self) -> int | None:
        """The quietest window of the last ``cut_search_s`` (the latest one, if several are
        as quiet), if it is quiet enough to cut in: a breath or a gap between words."""
        n = len(self._probs)
        quiet = min(range(max(1, n - self._cut_search), n), key=lambda i: (self._probs[i], -i))
        return quiet if self._probs[quiet] < self.config.threshold else None

    def _cut_monologue(self) -> PhraseAudio | None:
        """A phrase reached the limit: cut it at its quietest window of the last few
        seconds. Without one the phrase goes on to the first gap between words, and is cut
        right here only ``cut_search_s`` past the limit. What comes after the cut goes on
        as the next phrase."""
        c = self.config
        windows = self._phrase or []
        n = len(windows)
        quiet = self._quietest()
        at = quiet if quiet is not None else n
        rest, rest_probs = windows[at:], self._probs[at:]
        spoken = [i for i in range(at) if self._probs[i] >= c.neg_threshold]
        if spoken:
            self._speech_end = self._start + (spoken[-1] + 1) * WINDOW
        end = self._start + at * WINDOW
        self._phrase, self._silence = windows[:at], 0
        phrase = self._close(end)

        speech = [i for i, p in enumerate(rest_probs) if p >= c.neg_threshold]
        self._phrase, self._probs = rest, rest_probs
        self._before.clear()
        self._start = end
        self._speech_start = end + (speech[0] * WINDOW if speech else 0)
        self._speech_end = end + ((speech[-1] + 1) * WINDOW if speech else 0)
        self._silence = len(rest) - (speech[-1] + 1 if speech else 0)
        self._last_draft = 0
        return phrase

    def _emit(self, *, final: bool, end: int, settled: bool = False) -> PhraseAudio:
        audio = np.concatenate(self._phrase) if self._phrase else np.zeros(0, np.float32)
        audio = audio[: max(0, end - self._start)]
        speech_end = min(self._speech_end, self._start + len(audio))
        return PhraseAudio(self._key, self._start, audio, final, speech_end, settled)

    def _close(self, end: int) -> PhraseAudio | None:
        """End the phrase; None when it held too little speech to be worth transcribing."""
        phrase = self._emit(final=True, end=end) if self._enough_speech() else None
        if phrase is not None:
            self._key += 1
        else:
            # Dropped: if a draft of it was handed out, its final still has to come.
            if self._last_draft:
                phrase = PhraseAudio(self._key, self._start, np.zeros(0, np.float32), True, 0)
                self._key += 1
        # Silence after the phrase's end becomes the padding of the next one (after it only:
        # a phrase ended by a short pause keeps most of that pause as its own padding).
        after = self._phrase[(end - self._start) // WINDOW :] if self._phrase else []
        kept = after[-self._pad :] if self._silence else []
        self._before = deque(kept, maxlen=self._pad)
        self._phrase = None
        self._probs = []
        self._silence = self._last_draft = 0
        return phrase
