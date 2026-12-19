"""Phrases of a live call transcribed and published as segment events.

``LiveCapture.feed`` runs in the connection's thread: the VAD and the phrase cutters are
cheap. Speech recognition is not, so one worker thread per session does it: finals first,
then settled drafts, then the others. A draft that is still waiting when a newer draft of
the same phrase arrives is replaced, and a phrase whose final already came gets no more
drafts: the queue never grows faster than the model can follow. A settled draft holds the
final's audio (``phrases``): when the final comes with the same audio, the draft's text is
used and the phrase is not transcribed twice.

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
from dataclasses import dataclass, field

import numpy as np

from meeting_copilot.audio import Channel
from meeting_copilot.capture.phrases import CutterConfig, PhraseAudio, PhraseCutter
from meeting_copilot.capture.vad import SAMPLE_RATE, VADModel
from meeting_copilot.glossary import Glossary
from meeting_copilot.live import LiveSession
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
class CaptureStats:
    drafts: int = 0
    finals: int = 0
    echoes: int = 0
    failures: int = 0
    ready_early: int = 0  # finals whose text came from their settled draft
    passes: int = 0  # speech engine runs, drafts and finals: what the drafts cost
    engine_s: float = 0.0  # time the speech engine was busy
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
        cutter: CutterConfig | None = None,
        on_final: Callable[[], object] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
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
        # A settled draft's text, until its final: (the draft, text, raw text).
        self._ready: dict[tuple[Channel, int], tuple[PhraseAudio, str, str]] = {}
        self._finalized: set[tuple[Channel, int]] = set()
        self._ids: dict[tuple[Channel, int], int] = {}  # phrase -> segment id in the session
        self._shown: set[int] = set()  # segment ids with text on screen (draft or final)
        self._finals: dict[int, StoredSegment] = {}  # published finals by segment id
        self._recent_finals: dict[int, StoredSegment] = {}  # those within ECHO_WINDOW_S
        self._on_screen: dict[int, StoredSegment] = {}  # drafts shown, until their final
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

    def _draft(self, channel: Channel, key: tuple[Channel, int], queued: float) -> None:
        with self._lock:
            phrase = self._drafts.pop(key, None)
            if phrase is None or key in self._finalized:
                return
        if phrase.settled:
            self.stats.waits.append(self.clock() - queued)
        text, raw = self._recognize(phrase.samples)
        segment = self._segment(channel, phrase, text, raw)
        withdrawn: list[int] = []
        with self._lock:
            if phrase.settled and key not in self._finalized:
                self._ready[key] = (phrase, text, raw)
            if not text or key in self._finalized:  # the final overtook it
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
        try:
            if ready is not None and _same_audio(ready[0], phrase):
                _, text, raw = ready
                self.stats.ready_early += 1
            else:
                if len(phrase.samples):
                    self.stats.waits.append(self.clock() - queued)
                text, raw = self._recognize(phrase.samples)
        except Exception:
            # The draft on screen (if any) is the best text there is for this phrase: keep
            # it as the final rather than lose the phrase from the transcript.
            log.exception("live transcription of a final phrase failed")
            self.stats.failures += 1
            with self._lock:
                draft = self._on_screen.get(self._segment_id(key))
            if draft is None:
                self.session.publish(
                    "notice", {"level": "warning", "message": "Фраза не распозналась"}
                )
                return
            text, raw = draft.text, draft.text_raw
            self.session.publish(
                "notice",
                {
                    "level": "warning",
                    "message": "Фраза распозналась не до конца: сохранён черновик",
                },
            )
        segment = self._segment(channel, phrase, text, raw)
        withdrawn: list[int] = []
        with self._lock:
            seg_id = self._segment_id(key)
            self._on_screen.pop(seg_id, None)
            if text and channel is Channel.ME and self._echoes_them(segment):
                self.stats.echoes += 1
                text = ""
            if text and channel is Channel.THEM:
                withdrawn, finals = self._take_back_echoes(segment)
                self.stats.echoes += finals
            if text:
                self._finals[seg_id] = segment
                self._recent_finals[seg_id] = segment
            shown = seg_id in self._shown
            if text:
                self._shown.add(seg_id)
        for i in withdrawn:
            self.session.withdraw_segment(i)
        if text:
            self.stats.finals += 1
            self.session.publish_segment(seg_id, segment, final=True)
            self._record_latency(channel, phrase.speech_end)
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

    def _segment_id(self, key: tuple[Channel, int]) -> int:
        if key not in self._ids:
            self._ids[key] = next(self._next_id)
        return self._ids[key]

    @staticmethod
    def _segment(channel: Channel, phrase: PhraseAudio, text: str, raw: str) -> StoredSegment:
        return StoredSegment(channel, round(phrase.t_start, 3), round(phrase.t_end, 3), text, raw)

    def _record_latency(self, channel: Channel, speech_end: int) -> None:
        """Seconds from the moment the end of the speech reached the server to now."""
        with self._lock:
            arrived = next((t for n, t in self._arrivals[channel] if n >= speech_end), None)
        if arrived is not None:
            self.stats.latencies.append(max(0.0, self.clock() - arrived))
