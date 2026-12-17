"""GigaAM engine: how audio is cut into pieces and handed to the model.

The real model needs the gigaam extra (PyTorch) and 490 MB of weights, so these tests stand
in for both: ``torch`` with numpy, ``gigaam`` with a model that reports what it was given.
The real model is measured by ``mc bench`` on a Mac.
"""

import contextlib
import sys
import types
import urllib.error
from types import SimpleNamespace

import numpy as np
import pytest

from meeting_copilot.audio import SAMPLE_RATE
from meeting_copilot.config import Settings
from meeting_copilot.stt import create_engine
from meeting_copilot.stt.base import EngineUnavailableError
from meeting_copilot.stt.gigaam import MAX_PIECE_S, GigaAM, speech_pieces
from meeting_copilot.ui_text import user_message

STEP_S = 0.04  # GigaAM's voice detector scores 40 ms steps


class FakeASR:
    """Says how many seconds it heard, so a test can tell which piece went in."""

    def __init__(self):
        self.calls: list[float] = []

    def forward(self, wav, length):
        assert wav.ndim == 2 and wav.dtype == np.float32
        seconds = round(float(length[0]) / SAMPLE_RATE, 2)
        self.calls.append(seconds)
        return seconds, length

    def decode(self, encoded, lengths):
        return {"e2e": [f" Фраза {encoded} с. "], "raw": [f"фраза {encoded} с"]}


class FakeVAD:
    """Speech wherever a 40 ms step is loud."""

    step_sec = STEP_S

    def speech_probs(self, audio):
        step = int(STEP_S * SAMPLE_RATE)
        n = len(audio) // step
        return [float(np.abs(audio[i * step : (i + 1) * step]).max() > 0.1) for i in range(n)]


def fake_speech_timestamps(probs, step_sec, duration):
    """The real one adds hysteresis; plain runs of speech are enough here."""
    spans, start = [], None
    for i, p in enumerate([*list(probs), 0.0]):
        if p >= 0.5 and start is None:
            start = i
        elif p < 0.5 and start is not None:
            spans.append((start * step_sec, min(duration, i * step_sec)))
            start = None
    return spans


class FakeStreaming:
    def __init__(self, model, future_context_ms):
        self.fed = 0
        self.context = future_context_ms

    def transcribe_partial(self, waveform):
        self.fed += len(waveform)
        return {"e2e": SimpleNamespace(text="а" if self.fed % SAMPLE_RATE == 0 else "")}

    def flush(self):
        return {"e2e": SimpleNamespace(text=" конец")}


@pytest.fixture
def stubs(monkeypatch):
    """Stand-ins for torch and gigaam; returns the ASR model the engine will load."""
    asr = FakeASR()
    loaded: list[str] = []

    def load_model(name, **kwargs):
        loaded.append(name)
        assert kwargs["device"] == "cpu"
        return FakeVAD() if name == "vad" else asr

    threads: list[int] = []
    modules = {
        "torch": {
            "from_numpy": lambda a: a,
            "tensor": np.array,
            "inference_mode": contextlib.nullcontext,
            "set_num_threads": threads.append,
        },
        "gigaam": {"load_model": load_model},
        "gigaam.vad_utils": {"speech_timestamps": fake_speech_timestamps},
        "gigaam.streaming": {"GigaAMStreaming": FakeStreaming},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    asr.loaded = loaded
    asr.threads = threads
    return asr


def track(*parts):
    """Audio from (seconds, loud) parts: loud parts count as speech."""
    rng = np.random.default_rng(0)
    out = []
    for seconds, loud in parts:
        n = int(seconds * SAMPLE_RATE)
        out.append(rng.uniform(-0.5, 0.5, n) if loud else np.zeros(n))
    return np.concatenate(out).astype(np.float32)


# ------------------------------------------------------------------ cutting into pieces


def test_close_speech_is_joined_and_padded():
    assert speech_pieces([(1.0, 3.0), (3.5, 5.0)], 10.0) == [(0.8, 5.2)]


def test_a_long_pause_starts_a_new_piece():
    assert speech_pieces([(1.0, 3.0), (5.0, 6.0)], 10.0) == [(0.8, 3.2), (4.8, 6.2)]


def test_padding_stops_at_the_edges_of_the_audio():
    assert speech_pieces([(0.05, 2.0)], 2.1) == [(0.0, 2.1)]


def test_no_piece_is_longer_than_the_model_takes():
    # 70 s of talk with a short breath every 5 s, and one 65 s monologue without any.
    breaths = [(i * 5.0, i * 5.0 + 4.6) for i in range(14)]
    monologue = [(100.0, 165.0)]
    pieces = speech_pieces(breaths + monologue, 200.0)
    assert all(end - start <= MAX_PIECE_S + 1e-9 for start, end in pieces)
    covered = [s for s, _ in breaths + monologue]
    assert all(any(a <= s <= b for a, b in pieces) for s in covered)
    assert len([p for p in pieces if p[0] >= 99]) == 3  # 65 s in three equal parts


# ------------------------------------------------------------------ the engine


def test_a_live_phrase_goes_to_the_model_whole(stubs):
    audio = track((0.3, False), (2.0, True), (0.3, False))
    segments = GigaAM().transcribe(audio, language="ru", timestamps=False)
    assert stubs.calls == [2.6]
    assert segments == [segments[0]] and segments[0].start == 0.0
    assert segments[0].text == "Фраза 2.6 с."  # the e2e head, stripped


def test_times_come_from_the_voice_detector(stubs):
    # A reply after 4.5 s of silence must not be dated 0.0 (two-track calls interleave).
    audio = track((4.5, False), (1.5, True), (2.0, False))
    [segment] = GigaAM().transcribe(audio, language="ru")
    assert segment.start == pytest.approx(4.3, abs=0.05)
    assert segment.end == pytest.approx(6.2, abs=0.05)


def test_long_audio_is_cut_into_pieces_the_model_takes(stubs):
    parts = []
    for _ in range(12):
        parts += [(4.0, True), (1.0, False)]  # a pause long enough to cut at
    segments = GigaAM().transcribe(track(*parts), language="ru", timestamps=False)
    assert len(segments) == 12
    assert all(seconds <= MAX_PIECE_S for seconds in stubs.calls)
    assert [s.start for s in segments] == sorted(s.start for s in segments)


def test_silence_and_a_click_give_no_text(stubs):
    engine = GigaAM()
    assert engine.transcribe(np.zeros(SAMPLE_RATE * 3, np.float32), language="ru") == []
    assert engine.transcribe(np.ones(100, np.float32), language="ru") == []
    assert stubs.calls == []


def test_a_call_loads_only_the_speech_model(stubs):
    """Live phrases are short and timed by the pipeline: GigaAM's own voice detector, a
    second PyTorch model, is never loaded during a call."""
    engine = GigaAM()
    engine.load()
    engine.transcribe(track((1.0, True)), language="ru", timestamps=False)
    engine.transcribe(track((2.0, True)), language="ru", timestamps=False)
    assert stubs.loaded == ["v4_rnnt"]
    assert engine._vad is None


def test_the_detector_loads_once_when_times_are_needed_and_unloads(stubs):
    engine = GigaAM()
    engine.load()
    engine.transcribe(track((1.0, True)), language="ru")
    engine.transcribe(track((1.0, False), (1.0, True)), language="ru")
    assert stubs.loaded == ["v4_rnnt", "vad"]
    engine.unload()
    assert engine._model is None and engine._vad is None
    engine.transcribe(track((1.0, True)), language="ru")
    assert stubs.loaded == ["v4_rnnt", "vad", "v4_rnnt", "vad"]


def test_pytorch_gets_at_most_four_threads(stubs, monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 10)
    GigaAM().load()
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    GigaAM().load()
    monkeypatch.setattr("os.cpu_count", lambda: None)
    GigaAM().load()
    assert stubs.threads == [4, 2, 4]


def test_stream_feeds_chunks_and_flushes(stubs):
    steps = list(GigaAM().stream(track((2.0, True)), language="ru", chunk_s=0.5))
    assert [s.audio_end_s for s in steps] == [0.5, 1.0, 1.5, 2.0, 2.0]
    assert "".join(s.text for s in steps) == "аа конец"


def test_stream_refuses_a_look_ahead_the_model_was_not_trained_with(stubs):
    with pytest.raises(ValueError, match="160, 320, 640"):
        next(GigaAM().stream(track((1.0, True)), language="ru", delay_ms=500))


# ------------------------------------------------------------------ when it cannot run


def test_without_the_extra_it_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "gigaam", None)  # import gigaam raises ImportError
    with pytest.raises(EngineUnavailableError) as info:
        GigaAM().load()
    assert info.value.code == "no_extra" and "uv sync --extra gigaam" in str(info.value)
    assert "uv sync --extra gigaam" in user_message(info.value)


def test_a_failed_download_of_the_speech_model_is_explained(stubs, monkeypatch):
    def offline(name, **kwargs):
        raise urllib.error.URLError("cdn unreachable")

    monkeypatch.setattr(sys.modules["gigaam"], "load_model", offline)
    engine = GigaAM()
    with pytest.raises(
        EngineUnavailableError, match=r"gigaam weights .* Sber's CDN: URLError"
    ) as info:
        engine.load()
    assert engine._model is None
    assert user_message(info.value) == (
        "Не удалось скачать модель распознавания речи GigaAM v4_rnnt: проверьте сеть"
    )


def test_a_failed_download_of_the_detector_is_explained_when_it_is_needed(stubs, monkeypatch):
    def detector_offline(name, **kwargs):
        if name == "vad":
            raise urllib.error.URLError("cdn unreachable")
        stubs.loaded.append(name)
        return stubs

    monkeypatch.setattr(sys.modules["gigaam"], "load_model", detector_offline)
    engine = GigaAM()
    # A call does not need the detector: its failed download does not stop it.
    assert engine.transcribe(track((1.0, True)), language="ru", timestamps=False)
    with pytest.raises(EngineUnavailableError, match=r"gigaam weights .* URLError") as info:
        engine.transcribe(track((1.0, True)), language="ru")
    assert engine._vad is None and engine._model is not None  # the next file tries again
    assert user_message(info.value) == (
        "Не удалось скачать модель распознавания речи GigaAM vad: проверьте сеть"
    )


def test_it_can_be_chosen_in_settings():
    assert isinstance(create_engine(Settings(stt_engine="gigaam").stt_engine), GigaAM)
