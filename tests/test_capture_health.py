"""The microphone watch of agent calls: a "me" channel that sends nothing or only zeros is
reported once per stretch of silence, and its return is reported too. Synthetic frames,
100 ms each, as the agent sends them."""

import numpy as np
import pytest

from meeting_copilot.audio import Channel
from meeting_copilot.capture.health import BACK, NOTHING, SILENCE, WINDOW_S, MicWatch
from meeting_copilot.capture.vad import SAMPLE_RATE

FRAME = SAMPLE_RATE // 10
QUIET = np.random.default_rng(0).normal(0, 0.002, FRAME).astype(np.float32)  # a quiet room
ZEROS = np.zeros(FRAME, dtype=np.float32)


def run(watch: MicWatch, seconds: float, me: np.ndarray | None, them=ZEROS) -> list[str]:
    """Frames of both channels for ``seconds``; ``me`` None: the microphone sends nothing."""
    notices = []
    for _ in range(round(seconds * 10)):
        for channel, frame in ((Channel.ME, me), (Channel.THEM, them)):
            if frame is not None and (notice := watch.feed(channel, frame)):
                notices.append(notice)
    return notices


def test_a_working_microphone_is_never_reported():
    watch = MicWatch([Channel.ME, Channel.THEM])
    assert run(watch, 3 * WINDOW_S, QUIET) == []


def test_a_microphone_that_sends_nothing_is_reported_once_and_then_its_return():
    watch = MicWatch([Channel.ME, Channel.THEM])
    assert run(watch, WINDOW_S - 0.5, None) == []  # not before a whole stretch
    assert run(watch, 0.5, None) == [NOTHING]
    assert run(watch, 2 * WINDOW_S, None) == []  # said once, not every ten seconds
    assert run(watch, WINDOW_S, QUIET) == [BACK]
    assert "не присылает звук" in NOTHING and "--test-audio" in NOTHING


def test_a_microphone_that_sends_only_zeros_is_reported():
    watch = MicWatch([Channel.ME, Channel.THEM])
    assert run(watch, WINDOW_S, ZEROS) == [SILENCE]
    assert "полную тишину" in SILENCE


def test_a_microphone_that_stops_mid_call_is_reported():
    watch = MicWatch([Channel.ME, Channel.THEM])
    assert run(watch, 2 * WINDOW_S, QUIET) == []
    assert run(watch, WINDOW_S, None) == [NOTHING]


@pytest.mark.parametrize("channels", [[Channel.THEM], [Channel.MIXED]])
def test_calls_without_a_microphone_are_not_watched(channels):
    watch = MicWatch(channels)
    notices = [watch.feed(channels[0], ZEROS) for _ in range(3 * WINDOW_S * 10)]
    assert notices == [None] * len(notices)
