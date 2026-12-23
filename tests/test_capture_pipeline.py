"""Live transcription without a microphone or a model: synthetic audio, an energy VAD and
a scripted engine. Each phrase in a test is its own constant level and the engine turns
the level back into the text the test gave it, so every result can be checked exactly."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from meeting_copilot.audio import Channel
from meeting_copilot.capture.phrases import CutterConfig
from meeting_copilot.capture.pipeline import LiveCapture, is_echo
from meeting_copilot.capture.vad import WINDOW, EnergyVAD
from meeting_copilot.glossary import Glossary, Term
from meeting_copilot.live import LiveHub
from meeting_copilot.stt.base import Segment, STTEngine

W = WINDOW
SR = 16_000


def wins(n: int, value: float = 0.0) -> np.ndarray:
    """``n`` VAD windows of a constant level."""
    return np.full(n * W, value, dtype=np.float32)


def cat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts)


class LevelSTT(STTEngine):
    """Turns a phrase's loudest level back into the text the test gave that level.
    ``gate``: every call waits for it, to hold the worker at a known point."""

    name = "level"
    supports_prompt = True

    def __init__(self, texts: dict[float, str], gate: threading.Event | None = None):
        self.texts = texts
        self.gate = gate
        self.calls: list[dict] = []

    def transcribe(self, samples, *, language, prompt=None, timestamps=True):
        level = round(float(np.max(np.abs(samples))), 2) if len(samples) else 0.0
        self.calls.append({"level": level, "prompt": prompt, "timestamps": timestamps})
        if self.gate is not None:
            assert self.gate.wait(5), "the test never opened the gate"
        text = self.texts.get(level, "")
        if isinstance(text, Exception):
            raise text
        return [Segment(0.0, len(samples) / SR, text)] if text else []


GLOSSARY = Glossary([Term("Kubernetes", ("кубернетис",))])


def make_capture(engine, channels=(Channel.ME, Channel.THEM), **kwargs):
    session = LiveHub().create("Звонок", "agent")
    capture = LiveCapture(
        session,
        engine,
        EnergyVAD(),
        channels=list(channels),
        language="ru",
        glossary=GLOSSARY,
        **kwargs,
    )
    return session, capture


def segment_events(session) -> list[tuple[int, bool, str, str]]:
    return [
        (e.data["id"], e.data["final"], e.data["channel"], e.data["text"])
        for e in session.events
        if e.type == "segment"
    ]


def wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.005)


def phrase(level: float, start: int = 10, length: int = 30, total: int = 70) -> np.ndarray:
    """Silence, ``length`` windows at ``level`` from window ``start``, then silence."""
    return cat(wins(start), wins(length, level), wins(total - start - length))


def test_two_channels_become_one_timeline_of_text():
    engine = LevelSTT({0.3: "привет, кубернетис уже поднят", 0.5: "отлично, спасибо"})
    session, capture = make_capture(engine)
    capture.feed(Channel.ME, phrase(0.3))
    capture.feed(Channel.THEM, phrase(0.5, start=50, total=110))
    result = capture.finish()

    assert [(s.channel, s.text) for s in result] == [
        (Channel.ME, "привет, Kubernetes уже поднят"),
        (Channel.THEM, "отлично, спасибо"),
    ]
    assert result[0].text_raw == "привет, кубернетис уже поднят"
    assert result[0].t_start == pytest.approx(4 * W / SR, abs=1e-3)
    assert session.segments == result
    assert sorted(e[0] for e in segment_events(session)) == [1, 2]
    assert all(call["timestamps"] is False for call in engine.calls)  # live: text only
    assert all(call["prompt"] == GLOSSARY.prompt() for call in engine.calls)
    assert capture.stats.finals == 2 and capture.stats.drafts == 0
    assert capture.duration_s == pytest.approx(110 * W / SR)


def test_a_draft_and_its_final_share_one_segment_id():
    engine = LevelSTT({0.3: "это длинная фраза"})
    session, capture = make_capture(engine, channels=[Channel.ME])
    capture.feed(Channel.ME, cat(wins(10), wins(70, 0.3)))  # 2 s in: a draft
    wait_for(lambda: segment_events(session))
    capture.feed(Channel.ME, wins(30))
    capture.finish()
    assert segment_events(session) == [
        (1, False, "me", "это длинная фраза"),
        (1, True, "me", "это длинная фраза"),
    ]
    assert len(session.segments) == 1 and capture.stats.drafts == 1


def test_finals_go_first_and_stale_drafts_are_skipped():
    gate = threading.Event()
    engine = LevelSTT({0.3: "фраза"}, gate=gate)
    session, capture = make_capture(engine, channels=[Channel.ME])
    capture.feed(Channel.ME, cat(wins(10), wins(70, 0.3)))
    wait_for(lambda: len(engine.calls) == 1)  # the worker is busy with the first draft
    capture.feed(Channel.ME, wins(130, 0.3))  # two more drafts: only the newest waits
    capture.feed(Channel.ME, wins(30))  # and the final
    gate.set()
    capture.finish()
    assert len(engine.calls) == 2  # first draft, then the final; the waiting draft is dropped
    assert [(i, final) for i, final, _, _ in segment_events(session)] == [(1, False), (1, True)]


def test_the_wait_of_a_final_for_an_engine_busy_with_a_draft_is_counted():
    now = [0.0]
    gate = threading.Event()
    engine = LevelSTT({0.3: "моя фраза", 0.5: "их длинная фраза"}, gate=gate)
    _, capture = make_capture(engine, clock=lambda: now[0])
    capture.feed(Channel.THEM, cat(wins(10), wins(70, 0.5)))  # 2 s in: a draft
    wait_for(lambda: len(engine.calls) == 1)  # on the engine
    now[0] = 1.0
    capture.feed(Channel.ME, phrase(0.3))  # my phrase ends: its final waits for that draft
    now[0] = 3.0
    gate.set()
    capture.finish()
    assert capture.stats.waits == [pytest.approx(2.0), 0.0]  # mine, then theirs at the stop
    summary = capture.stats.summary()
    assert (summary["engine_wait_p95_s"], summary["engine_wait_max_s"]) == (2.0, 2.0)


def test_an_echo_of_the_other_side_in_the_microphone_is_dropped():
    engine = LevelSTT({0.5: "Релиз переносим на пятницу.", 0.4: "релиз переносим на пятницу"})
    session, capture = make_capture(engine)
    capture.feed(Channel.THEM, phrase(0.5))
    wait_for(lambda: segment_events(session))
    capture.feed(Channel.ME, phrase(0.4, start=12))
    result = capture.finish()
    assert [s.channel for s in result] == [Channel.THEM]
    assert [e[2] for e in segment_events(session)] == ["them"]  # never shown
    assert capture.stats.echoes == 1


def test_an_echo_shown_first_is_withdrawn_when_the_other_side_arrives():
    engine = LevelSTT({0.4: "релиз переносим на пятницу", 0.5: "Релиз переносим на пятницу."})
    session, capture = make_capture(engine)
    capture.feed(Channel.ME, phrase(0.4, start=12))
    wait_for(lambda: segment_events(session))
    capture.feed(Channel.THEM, phrase(0.5))
    result = capture.finish()
    assert [s.channel for s in result] == [Channel.THEM]
    assert session.segments == result
    assert segment_events(session) == [
        (1, True, "me", "релиз переносим на пятницу"),
        (1, True, "me", ""),  # taken back
        (2, True, "them", "Релиз переносим на пятницу."),
    ]


def test_same_words_at_another_time_or_other_words_at_the_same_time_are_kept():
    engine = LevelSTT({0.5: "да, согласен", 0.4: "да, согласен", 0.3: "нет, подожди"})
    _, capture = make_capture(engine)
    capture.feed(Channel.THEM, phrase(0.5, start=10, total=400))
    capture.feed(Channel.ME, cat(phrase(0.3, start=10), phrase(0.4, start=200, total=330)))
    result = capture.finish()
    assert [(s.channel, s.text) for s in result] == [
        (Channel.ME, "нет, подожди"),
        (Channel.THEM, "да, согласен"),
        (Channel.ME, "да, согласен"),  # ~8 s later: an answer, not an echo
    ]
    assert capture.stats.echoes == 0
    assert is_echo(result[2], result[1]) is False


def long_call(capture, blocks: int) -> None:
    """``blocks`` stretches of 70 windows (2.24 s): the other side says one of ten
    points each time, and the microphone in turn echoes it after, echoes it before,
    answers something else, or is quiet. The same words come back every 22 s."""
    for i in range(blocks):
        k, kind = i % 10, i % 4
        capture.feed(Channel.THEM, phrase(0.5 + k / 100))
        if kind == 0:  # the echo ends after the original: dropped when it arrives
            capture.feed(Channel.ME, phrase(0.3 + k / 100, start=12))
        elif kind == 1:  # ends first: shown, then taken back
            capture.feed(Channel.ME, phrase(0.7 + k / 100, start=8, length=25))
        elif kind == 2:
            capture.feed(Channel.ME, phrase(0.6 + k / 100))
        else:
            capture.feed(Channel.ME, wins(70))


def long_call_engine() -> LevelSTT:
    texts: dict[float, str] = {}
    for k in range(10):
        point = f"Пункт {k}: релиз готов, едем дальше."
        texts[round(0.5 + k / 100, 2)] = point
        texts[round(0.3 + k / 100, 2)] = texts[round(0.7 + k / 100, 2)] = point.lower()
        texts[round(0.6 + k / 100, 2)] = f"нет, подожди, а тесты {k}?"
    return LevelSTT(texts)


def test_echoes_are_looked_for_among_recent_phrases_only_with_the_same_result(monkeypatch):
    """An hour-long call has hundreds of finals; an echo can only be one of the last few
    seconds (AUDIT P7). On 220 stretches the window decides exactly as a full scan."""
    from meeting_copilot.capture import pipeline

    def run(window: float):
        monkeypatch.setattr(pipeline, "ECHO_WINDOW_S", window)
        _, capture = make_capture(long_call_engine())
        long_call(capture, 220)
        result = capture.finish()
        return capture, [(s.channel, s.t_start, s.text) for s in result]

    full, everything = run(float("inf"))
    windowed, recent = run(30.0)
    assert recent == everything
    assert windowed.stats.echoes == full.stats.echoes == 110  # both kinds, every time
    assert len(everything) == 220 + 55  # what they said, and the answers
    assert len(windowed._finals) == 275  # the meeting keeps everything
    assert len(windowed._recent_finals) < 40 < len(full._recent_finals)


def test_hallucinations_and_empty_results_never_reach_the_screen():
    engine = LevelSTT({0.3: "Продолжение следует...", 0.5: ""})
    session, capture = make_capture(engine)
    capture.feed(Channel.ME, phrase(0.3))
    capture.feed(Channel.THEM, phrase(0.5))
    assert capture.finish() == []
    assert segment_events(session) == []


def test_a_draft_on_screen_is_withdrawn_when_its_final_comes_out_empty():
    engine = LevelSTT({0.3: "э-э"})
    config = CutterConfig(min_speech_s=5.0, partial_every_s=1.0)
    session, capture = make_capture(engine, channels=[Channel.ME], cutter=config)
    capture.feed(Channel.ME, cat(wins(10), wins(40, 0.3)))
    wait_for(lambda: segment_events(session))
    capture.feed(Channel.ME, wins(30))
    assert capture.finish() == []
    assert segment_events(session) == [(1, False, "me", "э-э"), (1, True, "me", "")]


def test_a_phrase_that_fails_is_reported_and_the_rest_goes_on():
    engine = LevelSTT({0.3: RuntimeError("model crashed"), 0.5: "дальше всё хорошо"})
    session, capture = make_capture(engine)
    capture.feed(Channel.ME, phrase(0.3))
    capture.feed(Channel.THEM, phrase(0.5, start=50, total=110))
    result = capture.finish()
    assert [s.text for s in result] == ["дальше всё хорошо"]
    notices = [e.data for e in session.events if e.type == "notice"]
    assert notices == [{"level": "warning", "message": "Фраза не распозналась"}]
    assert capture.stats.failures == 1


def test_a_final_that_fails_keeps_the_draft_on_screen_as_its_text():
    """The draft is the best text there is for the phrase: it is saved, not lost."""

    class FailsAfterDraft(LevelSTT):
        def transcribe(self, samples, **kwargs):
            if self.calls:
                self.calls.append({})
                raise RuntimeError("model crashed")
            return super().transcribe(samples, **kwargs)

    engine = FailsAfterDraft({0.3: "это длинная фраза"})
    session, capture = make_capture(engine, channels=[Channel.ME])
    capture.feed(Channel.ME, cat(wins(10), wins(70, 0.3)))  # 2 s in: a draft
    wait_for(lambda: segment_events(session))
    capture.feed(Channel.ME, wins(30))
    result = capture.finish()
    assert [s.text for s in result] == ["это длинная фраза"]
    assert segment_events(session)[-1] == (1, True, "me", "это длинная фраза")
    notices = [e.data["message"] for e in session.events if e.type == "notice"]
    assert notices == ["Фраза распозналась не до конца: сохранён черновик"]
    assert capture.stats.failures == 1


def test_audio_for_a_channel_that_was_not_announced_is_refused():
    _, capture = make_capture(LevelSTT({}), channels=[Channel.ME])
    with pytest.raises(ValueError, match="them"):
        capture.feed(Channel.THEM, wins(10))
    assert capture.finish() == []


def test_latency_is_measured_from_when_the_end_of_speech_arrived():
    now = [0.0]
    gate = threading.Event()
    finals_seen: list[int] = []
    engine = LevelSTT({0.3: "привет"}, gate=gate)
    _, capture = make_capture(
        engine,
        channels=[Channel.ME],
        clock=lambda: now[0],
        on_final=lambda: finals_seen.append(1),
    )
    audio = phrase(0.3)  # speech ends at sample 40 * 512 = 20480: in the 13th 0.1 s chunk
    for i in range(0, len(audio), 1600):
        now[0] = i / 1600 * 0.1
        capture.feed(Channel.ME, audio[i : i + 1600])
        if i == 14 * 1600:  # the settled draft is out (to sample 23552): the worker takes it
            wait_for(lambda: engine.calls)
    now[0] = 5.0  # the model took its time
    gate.set()
    capture.finish()
    assert capture.stats.latencies == [pytest.approx(5.0 - 1.2)]
    summary = capture.stats.summary()
    assert summary.pop("engine_passes") == 1
    assert summary.pop("engine_busy_s") == 3.6  # the settled draft, from 1.4 s to 5.0
    assert (summary.pop("speakers"), summary.pop("speakers_busy_s")) == (0, 0.0)  # no model
    assert summary.pop("speaker_turns") == 0
    assert summary == {
        "drafts": 1,  # the settled draft: the final took its text
        "finals": 1,
        "echoes_dropped": 0,
        "failures": 0,
        "finals_ready_early": 1,
        "latency_p50_s": 3.8,
        "latency_p95_s": 3.8,
        "latency_max_s": 3.8,
        "engine_wait_p95_s": 0.0,  # the engine was free when the settled draft came
        "engine_wait_max_s": 0.0,
    }
    assert finals_seen == [1]


def test_a_settled_draft_gives_its_final_the_text_without_a_second_pass():
    engine = LevelSTT({0.3: "привет"})
    session, capture = make_capture(engine, channels=[Channel.ME])
    capture.feed(Channel.ME, cat(wins(10), wins(30, 0.3), wins(6)))  # speech + its padding
    wait_for(lambda: segment_events(session))  # transcribed while the silence goes on
    capture.feed(Channel.ME, wins(30))  # the end of the phrase is confirmed
    capture.finish()
    assert len(engine.calls) == 1
    assert segment_events(session) == [(1, False, "me", "привет"), (1, True, "me", "привет")]
    assert capture.stats.summary()["finals_ready_early"] == 1
    assert capture.stats.passes == 1


def test_speech_after_a_settled_draft_makes_the_final_transcribe_again():
    gate = threading.Event()
    engine = LevelSTT({0.3: "раз"}, gate=gate)
    session, capture = make_capture(engine, channels=[Channel.ME])
    capture.feed(Channel.ME, cat(wins(10), wins(30, 0.3), wins(8)))
    wait_for(lambda: len(engine.calls) == 1)  # the settled draft, held at the gate
    capture.feed(Channel.ME, cat(wins(20, 0.3), wins(30)))  # the person went on
    gate.set()
    capture.finish()
    assert len(engine.calls) == 2  # the first settled draft, then the longer final
    assert capture.stats.ready_early == 0
    assert capture.stats.passes == 2
    assert segment_events(session)[-1] == (1, True, "me", "раз")


def test_only_text_leaves_the_pipeline():
    engine = LevelSTT({0.3: "привет"})
    session, capture = make_capture(engine, channels=[Channel.ME])
    capture.feed(Channel.ME, phrase(0.3))
    capture.finish()
    plain = (str, int, float, bool, Channel, type(None))
    assert all(isinstance(v, plain) for s in session.segments for v in vars(s).values())
    assert all(isinstance(v, plain) for e in session.events for v in e.data.values())


ECHO = {0.5: "Релиз переносим на пятницу.", 0.4: "релиз переносим на пятницу"}


def test_an_echo_draft_is_never_shown():
    session, capture = make_capture(LevelSTT(ECHO))
    capture.feed(Channel.THEM, cat(wins(10), wins(70, 0.5)))  # 2 s in: a draft of them
    wait_for(lambda: segment_events(session))
    capture.feed(Channel.ME, cat(wins(12), wins(68, 0.4)))  # the loudspeakers, in the mic
    capture.feed(Channel.THEM, wins(30))
    capture.feed(Channel.ME, wins(30))
    result = capture.finish()
    assert [s.channel for s in result] == [Channel.THEM]
    assert {e[2] for e in segment_events(session)} == {"them"}  # "me" never on screen


def test_an_echo_draft_shown_first_is_withdrawn_when_the_other_side_speaks():
    session, capture = make_capture(LevelSTT(ECHO))
    capture.feed(Channel.ME, cat(wins(12), wins(68, 0.4)))
    wait_for(lambda: segment_events(session))  # the mic's draft came first: shown
    capture.feed(Channel.THEM, cat(wins(10), wins(70, 0.5)))
    wait_for(lambda: len(segment_events(session)) >= 3)
    assert segment_events(session)[:3] == [
        (1, False, "me", "релиз переносим на пятницу"),
        (1, True, "me", ""),  # taken back as soon as the other side's draft arrived
        (2, False, "them", "Релиз переносим на пятницу."),
    ]
    capture.feed(Channel.ME, wins(30))
    capture.feed(Channel.THEM, wins(30))
    assert [s.channel for s in capture.finish()] == [Channel.THEM]
    assert capture.stats.echoes == 1  # one echo phrase, counted once
