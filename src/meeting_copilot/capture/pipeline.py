"""Phrases of a live call transcribed and published as segment events.

``LiveCapture.feed`` runs in the connection's thread: the VAD and the phrase cutters are
cheap. Speech recognition is not, so one worker thread per session does it: finals first,
then settled drafts, then the others. A draft that is still waiting when a newer draft of
the same phrase arrives is replaced, and a phrase whose final already came gets no more
drafts: the queue never grows faster than the model can follow. A settled draft holds the
final's audio (``phrases``): when the final comes with the same audio, the draft's text is
used and the phrase is not transcribed twice.

Speakers (ADR 0013): with a voice model, the other side's phrases are told apart by voice.
A phrase in which another person takes over (ADR 0014) is cut there: each part is
transcribed by itself and becomes a line of its own. Until the phrase is over its drafts are
one line, whose id the first part keeps. Who said a phrase may become clear only later, when
more was heard of its speaker: then its final is published again under the same id, with the
same text and another ``speaker``.

Echo: with loudspeakers instead of headphones, the microphone also hears the other side.
Such a "me" phrase overlaps a "them" phrase in time and says nearly the same words. It is
compared with what the other side said so far, drafts included: an echo is never shown,
and one that was shown before the other side's words arrived is taken back.

Only text leaves this module: a phrase's audio is dropped once it is transcribed.
"""

from __future__ import annotations

import difflib
import itertools
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from meeting_copilot.audio import Channel
from meeting_copilot.capture.phrases import CutterConfig, PhraseAudio, PhraseCutter
from meeting_copilot.capture.vad import SAMPLE_RATE, VADModel
from meeting_copilot.glossary import Glossary
from meeting_copilot.live import LiveSession
from meeting_copilot.speakers import Heard, SpeakerModel, Voices
from meeting_copilot.stt.base import STTEngine, is_hallucination
from meeting_copilot.transcripts import StoredSegment

log = logging.getLogger("meeting_copilot.capture")

ECHO_SIMILARITY = 0.6  # share of matching characters between a "me" and a "them" phrase
ECHO_SLACK_S = 1.0  # how far apart in time they may still be one sound
# Finals that ended this long before a new phrase starts are not compared with it: they
# cannot be its echo (ECHO_SLACK_S), and an hour-long call has hundreds of them (AUDIT P7).
# Wider than the longest phrase, so a phrase whose final comes late is still compared.
ECHO_WINDOW_S = 30.0
_FINAL, _SETTLED, _DRAFT, _STOP = 0, 1, 2, 3  # queue priorities


def _norm(text: str) -> str:
    text = text.lower().replace("ё", "е")
    return " ".join("".join(ch for ch in text if ch.isalnum() or ch.isspace()).split())


def _same_audio(draft: PhraseAudio, final: PhraseAudio) -> bool:
    return draft.start == final.start and np.array_equal(draft.samples, final.samples)


def is_echo(me: StoredSegment, them: StoredSegment) -> bool:
    if min(me.t_end, them.t_end) - max(me.t_start, them.t_start) < -ECHO_SLACK_S:
        return False
    a, b = _norm(me.text), _norm(them.text)
    return bool(a and b) and difflib.SequenceMatcher(None, a, b).ratio() >= ECHO_SIMILARITY


@dataclass
class _Part:
    """What one person says in a phrase: mostly all of it."""

    phrase: PhraseAudio  # its audio only
    text: str
    raw: str
    heard: Heard | None = None


@dataclass
class _Ready:
    """What a settled draft leaves for its final: the final has the same audio."""

    phrase: PhraseAudio
    parts: list[_Part]


@dataclass
class CaptureStats:
    drafts: int = 0
    finals: int = 0
    echoes: int = 0
    failures: int = 0
    ready_early: int = 0  # finals whose text came from their settled draft
    passes: int = 0  # speech engine runs, drafts and finals: what the drafts cost
    engine_s: float = 0.0  # time the speech engine was busy
    speakers: int = 0  # voices told apart on the other side
    turns: int = 0  # times a phrase was cut because another person took over
    speakers_s: float = 0.0  # time the voice model was busy
    latencies: list[float] = field(default_factory=list)  # end of speech -> final published
    # Finals and settled drafts that needed the speech engine: how long they waited for it
    # (a draft or the other channel's phrase was on it). The tail of the latency.
    waits: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        lat, waits = sorted(self.latencies), sorted(self.waits)

        def pct(p: float, values: list[float]) -> float | None:
            return round(values[min(len(values) - 1, int(p * len(values)))], 3) if values else None

        return {
            "drafts": self.drafts,
            "finals": self.finals,
            "echoes_dropped": self.echoes,
            "failures": self.failures,
            "finals_ready_early": self.ready_early,
            "engine_passes": self.passes,
            "engine_busy_s": round(self.engine_s, 1),
            "speakers": self.speakers,
            "speaker_turns": self.turns,
            "speakers_busy_s": round(self.speakers_s, 1),
            "latency_p50_s": pct(0.5, lat),
            "latency_p95_s": pct(0.95, lat),
            "latency_max_s": round(lat[-1], 3) if lat else None,
            "engine_wait_p95_s": pct(0.95, waits),
            "engine_wait_max_s": round(waits[-1], 3) if waits else None,
        }


class LiveCapture:
    def __init__(
        self,
        session: LiveSession,
        engine: STTEngine,
        vad: VADModel,
        *,
        channels: list[Channel],
        language: str,
        glossary: Glossary | Callable[[], Glossary],
        speakers: SpeakerModel | None = None,
        cutter: CutterConfig | None = None,
        on_final: Callable[[], object] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """``speakers``: None keeps everyone on the other side one «Собеседник»."""
        self.session = session
        self.engine = engine
        self.language = language
        self._glossary_source = glossary
        self.prompt = self._get_glossary().prompt() if engine.supports_prompt else None
        self.on_final = on_final
        self.clock = clock
        self.stats = CaptureStats()
        self._cutters = {ch: PhraseCutter(vad.stream(), cutter) for ch in channels}
        self._received = dict.fromkeys(channels, 0)  # samples per channel so far
        self._arrivals: dict[Channel, deque[tuple[int, float]]] = {
            ch: deque(maxlen=4096) for ch in channels
        }
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._order = itertools.count()
        self._lock = threading.Lock()
        self._drafts: dict[tuple[Channel, int], PhraseAudio] = {}  # newest waiting draft
        self._ready: dict[tuple[Channel, int], _Ready] = {}  # until their finals
        self._finalized: set[tuple[Channel, int]] = set()
        self._ids: dict[tuple[Channel, int], int] = {}  # phrase -> segment id in the session
        self._shown: set[int] = set()  # segment ids with text on screen (draft or final)
        self._finals: dict[int, StoredSegment] = {}  # published finals by segment id
        self._recent_finals: dict[int, StoredSegment] = {}  # those within ECHO_WINDOW_S
        self._on_screen: dict[int, StoredSegment] = {}  # drafts shown, until their final
        # The microphone is one person: only the other side is told apart.
        self._voices: dict[Channel, Voices] = {
            ch: Voices(speakers) for ch in channels if speakers and ch is not Channel.ME
        }
        self._guesses: dict[tuple[Channel, int], str] = {}  # who drafts say is speaking
        self._next_id = itertools.count(1)
        self._finishing = False
        self._worker = threading.Thread(target=self._run, daemon=True, name=f"capture-{session.id}")
        self._worker.start()

    def _get_glossary(self) -> Glossary:
        if callable(self._glossary_source):
            return self._glossary_source()
        return self._glossary_source

    @property
    def glossary(self) -> Glossary:
        return self._get_glossary()

    @property
    def duration_s(self) -> float:
        return max(self._received.values(), default=0) / SAMPLE_RATE

    def feed(self, channel: Channel, samples: np.ndarray) -> None:
        """Audio of one channel, in order. Not thread-safe: one connection feeds it."""
        cutter = self._cutters.get(channel)
        if cutter is None:
            raise ValueError(f"channel {channel.value!r} was not announced")
        self._received[channel] += len(samples)
        with self._lock:  # the worker reads the arrival times
            self._arrivals[channel].append((self._received[channel], self.clock()))
        for phrase in cutter.feed(samples):
            self._submit(channel, phrase)

    def finish(self, timeout: float = 300.0) -> list[StoredSegment]:
        """End of the call: the last phrases are cut and transcribed (drafts are skipped).
        Returns the final segments in time order."""
        for channel, cutter in self._cutters.items():
            for phrase in cutter.flush():
                self._submit(channel, phrase)
        self._finishing = True
        self._queue.put((_STOP, next(self._order), None, None, 0.0))
        self._worker.join(timeout)
        with self._lock:
            return sorted(self._finals.values(), key=lambda s: (s.t_start, s.channel.value))

    # ------------------------------------------------------------------ worker

    def _submit(self, channel: Channel, phrase: PhraseAudio) -> None:
        key, now = (channel, phrase.key), self.clock()
        if phrase.final:
            self._queue.put((_FINAL, next(self._order), channel, phrase, now))
            return
        with self._lock:
            waiting = key in self._drafts
            self._drafts[key] = phrase  # the worker takes the newest one
        if phrase.settled:  # ahead of other drafts; an entry left behind finds nothing
            self._queue.put((_SETTLED, next(self._order), channel, key, now))
        elif not waiting:
            self._queue.put((_DRAFT, next(self._order), channel, key, now))

    def _run(self) -> None:
        while True:
            priority, _, channel, item, queued = self._queue.get()
            if priority == _STOP:
                return
            try:
                if priority == _FINAL:
                    self._final(channel, item, queued)
                elif not self._finishing:
                    self._draft(channel, item, queued)
            except Exception:  # one bad phrase must not stop the transcript
                log.exception("live transcription failed")
                self.stats.failures += 1
                self.session.publish(
                    "notice", {"level": "warning", "message": "Фраза не распозналась"}
                )

    def _recognize(self, samples: np.ndarray) -> tuple[str, str]:
        if not len(samples):
            return "", ""
        glossary = self._get_glossary()
        prompt = glossary.prompt() if self.engine.supports_prompt else None
        began = self.clock()
        try:
            segments = self.engine.transcribe(
                samples, language=self.language, prompt=prompt, timestamps=False
            )
        finally:
            self.stats.passes += 1
            self.stats.engine_s += self.clock() - began
        raw = " ".join(s.text.strip() for s in segments if s.text.strip())
        if not raw or is_hallucination(raw):
            return "", raw
        return glossary.apply(raw), raw

    def _listen(self, channel: Channel, phrase: PhraseAudio) -> list[_Part]:
        """The words of a whole phrase, by who says them; empty: there were none."""
        parts = []
        for part, heard in self._by_person(channel, phrase):
            text, raw = self._recognize(part.samples)
            if text:
                parts.append(_Part(part, text, raw, heard or self._hear(channel, part.samples)))
        return parts

    def _by_person(
        self, channel: Channel, phrase: PhraseAudio
    ) -> list[tuple[PhraseAudio, Heard | None]]:
        """The phrase cut where another person takes over, and what the voice model heard
        in each part, if it already ran."""
        voices = self._voices.get(channel)
        if voices is None or not len(phrase.samples):
            return [(phrase, None)]
        began = self.clock()
        try:
            turns = voices.turns(phrase.samples)
        except Exception:
            log.exception("a phrase was not cut by speaker")
            return [(phrase, None)]
        finally:
            self.stats.speakers_s += self.clock() - began
        return [
            (replace(phrase, start=phrase.start + start, samples=phrase.samples[start:end]), heard)
            for start, end, heard in turns
        ]

    def _hear(self, channel: Channel, samples: np.ndarray) -> Heard | None:
        """The voice in a phrase; None when it is not told apart (or could not be: the
        text matters more, so a failing voice model costs only the speaker)."""
        voices = self._voices.get(channel)
        if voices is None:
            return None
        began = self.clock()
        try:
            return voices.hear(samples)
        except Exception:
            log.exception("the voice of a phrase was not recognized")
            return None
        finally:
            self.stats.speakers_s += self.clock() - began

    def _guess(
        self, key: tuple[Channel, int], phrase: PhraseAudio, heard: Heard | None
    ) -> str | None:
        """Who is speaking in a draft, None for unknown. ``heard``: from a settled draft;
        for the others the model runs until there is an answer."""
        channel, known = key[0], self._guesses.get(key)
        voices = self._voices.get(channel)
        if voices is None or voices.count < 2:
            return known
        if heard is None and known is None:
            heard = self._hear(channel, phrase.samples)
        guess = (voices.guess(heard) if heard else None) or known
        if guess:
            self._guesses[key] = guess
        return guess

    def _who_spoke(self, channel: Channel, seg_id: int, part: _Part) -> str | None:
        """The speaker of a final, which the channel's voices learn from."""
        voices = self._voices.get(channel)
        heard = part.heard or self._hear(channel, part.phrase.samples)
        if voices is None or heard is None:
            return None
        began = self.clock()
        try:
            voices.add(seg_id, part.phrase.samples, heard)
        except Exception:
            log.exception("the speaker of a phrase was not found")
            return None
        finally:
            self.stats.speakers_s += self.clock() - began
            self.stats.speakers = max(v.count for v in self._voices.values())
        return voices.labels()[seg_id]

    def _relabel(self, channel: Channel) -> None:
        """Earlier finals whose speaker became known (or turned out to be another one)."""
        voices = self._voices.get(channel)
        for seg_id, speaker in voices.labels().items() if voices else ():
            with self._lock:
                old = self._finals.get(seg_id)
                if old is None or old.speaker == speaker:
                    continue
                new = self._finals[seg_id] = replace(old, speaker=speaker)
            self.session.publish_segment(seg_id, new, final=True)

    def _draft(self, channel: Channel, key: tuple[Channel, int], queued: float) -> None:
        with self._lock:
            phrase = self._drafts.pop(key, None)
            if phrase is None or key in self._finalized:
                return
        if phrase.settled:
            self.stats.waits.append(self.clock() - queued)
            parts = self._listen(channel, phrase)
        else:
            text, raw = self._recognize(phrase.samples)
            parts = [_Part(phrase, text, raw)] if text else []
        speaker = self._guess(key, phrase, parts[0].heard) if parts else None
        segment = self._whole(channel, phrase, parts, speaker)
        withdrawn: list[int] = []
        with self._lock:
            if phrase.settled and key not in self._finalized:
                self._ready[key] = _Ready(phrase, parts)
            if not parts or key in self._finalized:  # the final overtook it
                return
            if channel is Channel.ME and self._echoes_them(segment):
                return  # the loudspeakers: never on screen
            seg_id = self._segment_id(key)
            self._shown.add(seg_id)
            self._on_screen[seg_id] = segment
            if channel is Channel.THEM:
                withdrawn, _ = self._take_back_echoes(segment)
        for i in withdrawn:
            self.session.withdraw_segment(i)
        self.stats.drafts += 1
        self.session.publish_segment(seg_id, segment, final=False)

    def _final(self, channel: Channel, phrase: PhraseAudio, queued: float) -> None:
        key = (channel, phrase.key)
        with self._lock:
            self._finalized.add(key)
            self._drafts.pop(key, None)
            ready = self._ready.pop(key, None)
            seg_id = self._segment_id(key)
        self._guesses.pop(key, None)
        try:
            if ready is not None and _same_audio(ready.phrase, phrase):
                parts = ready.parts
                self.stats.ready_early += 1
            else:
                if len(phrase.samples):
                    self.stats.waits.append(self.clock() - queued)
                parts = self._listen(channel, phrase)
        except Exception:
            # The draft on screen (if any) is the best text there is for this phrase: keep
            # it as the final rather than lose the phrase from the transcript.
            log.exception("live transcription of a final phrase failed")
            self.stats.failures += 1
            with self._lock:
                draft = self._on_screen.get(seg_id)
            if draft is None:
                self.session.publish(
                    "notice", {"level": "warning", "message": "Фраза не распозналась"}
                )
                return
            parts = [_Part(phrase, draft.text, draft.text_raw)]
            self.session.publish(
                "notice",
                {
                    "level": "warning",
                    "message": "Фраза распозналась не до конца: сохранён черновик",
                },
            )
        # The microphone hears the phrase whole, so its echo is looked for in the whole.
        whole = self._whole(channel, phrase, parts, None)
        ids = [seg_id, *(next(self._next_id) for _ in parts[1:])]
        lines = {
            i: self._segment(
                channel, part.phrase, part.text, part.raw, self._who_spoke(channel, i, part)
            )
            for i, part in zip(ids, parts, strict=False)
        }
        withdrawn: list[int] = []
        with self._lock:
            self._on_screen.pop(seg_id, None)
            if lines and channel is Channel.ME and self._echoes_them(whole):
                self.stats.echoes += 1
                lines = {}
            if lines and channel is Channel.THEM:
                withdrawn, finals = self._take_back_echoes(whole)
                self.stats.echoes += finals
            shown = seg_id in self._shown
            if lines:
                self._finals.update(lines)
                self._recent_finals[seg_id] = whole
                self._shown.update(lines)
        for i in withdrawn:
            self.session.withdraw_segment(i)
        if lines:
            self.stats.finals += 1
            self.stats.turns += len(lines) - 1
            for i, line in lines.items():
                self.session.publish_segment(i, line, final=True)
            self._record_latency(channel, phrase.speech_end)
            self._relabel(channel)
            if self.on_final is not None:
                self.on_final()
        elif shown:  # a draft is on screen: its final is empty, so the line goes away
            self.session.withdraw_segment(seg_id)

    def _recent(self, segment: StoredSegment) -> dict[int, StoredSegment]:
        """Under the lock: the finals that may still be an echo of ``segment`` or have
        one; older ones are dropped from the window for good (``_finals`` keeps them)."""
        horizon = segment.t_start - ECHO_WINDOW_S
        for i in [i for i, s in self._recent_finals.items() if s.t_end < horizon]:
            del self._recent_finals[i]
        return self._recent_finals

    def _echoes_them(self, me: StoredSegment) -> bool:
        """Under the lock: does a "me" phrase repeat what the other side said (or is
        saying: its drafts count too)?"""
        said = [*self._recent(me).values(), *self._on_screen.values()]
        return any(is_echo(me, s) for s in said if s.channel is Channel.THEM)

    def _take_back_echoes(self, them: StoredSegment) -> tuple[list[int], int]:
        """Under the lock: the "me" lines on screen that echo ``them``, forgotten here.
        Returns their ids, and how many of them were finals (a phrase counts once)."""

        def echoes(lines: dict[int, StoredSegment]) -> list[int]:
            return [i for i, s in lines.items() if s.channel is Channel.ME and is_echo(s, them)]

        finals, drafts = echoes(self._recent(them)), echoes(self._on_screen)
        for i in finals:
            self._finals.pop(i)
            self._recent_finals.pop(i)
        for i in drafts:
            self._on_screen.pop(i)
        return finals + drafts, len(finals)

    @classmethod
    def _whole(
        cls, channel: Channel, phrase: PhraseAudio, parts: list[_Part], speaker: str | None
    ) -> StoredSegment:
        """The phrase as one line, whoever speaks in it."""
        text, raw = " ".join(p.text for p in parts), " ".join(p.raw for p in parts)
        return cls._segment(channel, phrase, text, raw, speaker)

    def _segment_id(self, key: tuple[Channel, int]) -> int:
        if key not in self._ids:
            self._ids[key] = next(self._next_id)
        return self._ids[key]

    @staticmethod
    def _segment(
        channel: Channel, phrase: PhraseAudio, text: str, raw: str, speaker: str | None
    ) -> StoredSegment:
        start, end = round(phrase.t_start, 3), round(phrase.t_end, 3)
        return StoredSegment(channel, start, end, text, raw, speaker)

    def _record_latency(self, channel: Channel, speech_end: int) -> None:
        """Seconds from the moment the end of the speech reached the server to now."""
        with self._lock:
            arrived = next((t for n, t in self._arrivals[channel] if n >= speech_end), None)
        if arrived is not None:
            self.stats.latencies.append(max(0.0, self.clock() - arrived))
