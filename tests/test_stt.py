import sys
import threading
import time
import types

import httpx2
import numpy as np
import pytest

from meeting_copilot.audio import SAMPLE_RATE
from meeting_copilot.stt import SerialSTT, STTEngine, create_engine, is_hallucination
from meeting_copilot.stt.base import EngineUnavailableError
from meeting_copilot.stt.fake import FakeSTT


@pytest.mark.parametrize(
    "text",
    ["Продолжение следует...", "Субтитры сделал DimaTorzok", "  ", "Спасибо за просмотр!"],
)
def test_known_whisper_hallucinations_are_detected(text):
    assert is_hallucination(text)


@pytest.mark.parametrize(
    "text",
    [
        "Давайте продолжим, продолжение следует после обеда, а сейчас обсудим релиз и сроки",
        "Задеплоим в Kubernetes до пятницы",
    ],
)
def test_real_speech_is_kept(text):
    assert not is_hallucination(text)


def test_fake_engine_covers_whole_track():
    engine = FakeSTT(script=["раз", "два"], segment_s=4.0)
    segments = engine.transcribe(np.zeros(10 * SAMPLE_RATE, np.float32), language="ru")
    assert [s.text for s in segments] == ["раз", "два", "раз"]
    assert segments[0].start == 0.0 and segments[-1].end == 10.0


def test_create_engine_by_name():
    assert create_engine("fake").name == "fake"
    with pytest.raises(ValueError, match="unknown"):
        create_engine("unknown")


def test_whisper_segments_use_word_times_and_drop_hallucinations():
    from meeting_copilot.stt.whisper_mlx import WhisperMLX

    seen = {}

    def fake_transcribe(samples, **kwargs):
        seen.update(kwargs)
        return {
            "segments": [
                # Segment time says 0.0, but the first word starts after a long silence.
                {
                    "start": 0.0,
                    "end": 8.4,
                    "text": " Отлично, посмотрю.",
                    "words": [{"start": 4.06, "end": 4.7}, {"start": 4.8, "end": 8.3}],
                },
                {"start": 8.4, "end": 30.0, "text": "Продолжение следует...", "words": []},
                {"start": 30.0, "end": 31.0, "text": "Без слов", "words": []},
            ]
        }

    engine = WhisperMLX()
    engine._transcribe = fake_transcribe  # skip loading the real model
    segments = engine.transcribe(
        np.zeros(SAMPLE_RATE, np.float32), language="ru-RU", prompt="Термины: Jira."
    )
    assert [(s.start, s.end, s.text) for s in segments] == [
        (4.06, 8.3, "Отлично, посмотрю."),
        (30.0, 31.0, "Без слов"),
    ]
    assert seen["language"] == "ru"
    assert seen["initial_prompt"] == "Термины: Jira."
    assert seen["word_timestamps"] is True
    assert seen["condition_on_previous_text"] is False


def test_whisper_decodes_a_live_phrase_once_within_a_token_budget():
    from meeting_copilot.stt.whisper_mlx import WhisperMLX

    calls: list[dict] = []

    def fake_transcribe(samples, **kwargs):
        calls.append(kwargs)
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "Привет", "words": []}]}

    engine = WhisperMLX()
    engine._transcribe = fake_transcribe
    for seconds in (1, 3, 30):
        engine.transcribe(
            np.zeros(seconds * SAMPLE_RATE, np.float32), language="ru", timestamps=False
        )
    engine.transcribe(np.zeros(3 * SAMPLE_RATE, np.float32), language="ru")  # a recording
    # One pass at temperature 0, not up to six; 12 tokens a second and 24 more, at most 224.
    assert [c["temperature"] for c in calls[:3]] == [0.0, 0.0, 0.0]
    assert [c["sample_len"] for c in calls[:3]] == [36, 60, 224]
    assert "temperature" not in calls[3] and "sample_len" not in calls[3]  # Whisper's defaults


def _stub_modules(monkeypatch, **modules):
    """Stand-ins for the Apple Silicon packages, so the load path runs on any machine."""
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)


def _offline(*args, **kwargs):
    raise httpx2.ConnectError("403 Forbidden")


def test_whisper_explains_a_failed_weights_download(monkeypatch):
    from meeting_copilot.stt.whisper_mlx import WhisperMLX

    holder = type("ModelHolder", (), {"get_model": staticmethod(_offline)})
    _stub_modules(
        monkeypatch,
        **{
            "mlx": {},
            "mlx.core": {"float16": "float16"},
            "mlx_whisper": {"transcribe": _offline},
            "mlx_whisper.transcribe": {"ModelHolder": holder},
        },
    )
    with pytest.raises(EngineUnavailableError, match=r"whisper-mlx weights .* ConnectError"):
        WhisperMLX().load()


def test_nemotron_explains_a_failed_weights_download(monkeypatch):
    from meeting_copilot.stt.nemotron_mlx import NemotronMLX

    def missing(repo):
        raise OSError(f"{repo} is not in the cache")

    _stub_modules(monkeypatch, **{"mlx_audio": {}, "mlx_audio.stt": {"load": missing}})
    with pytest.raises(EngineUnavailableError, match=r"nemotron-mlx weights .* OSError"):
        NemotronMLX().load()


def test_serial_stt_lets_one_thread_at_a_time_into_the_engine():
    class Slow(STTEngine):
        name = "slow"
        supports_prompt = True

        def __init__(self):
            self.inside = self.most = 0
            self.lock = threading.Lock()
            self.seen: list[bool] = []

        def transcribe(self, samples, *, language, prompt=None, timestamps=True):
            with self.lock:
                self.inside += 1
                self.most = max(self.most, self.inside)
            time.sleep(0.02)
            with self.lock:
                self.inside -= 1
            self.seen.append(timestamps)
            return []

    inner = Slow()
    shared = SerialSTT(inner)
    assert (shared.name, shared.supports_prompt) == ("slow", True)
    threads = [
        threading.Thread(
            target=shared.transcribe,
            args=(np.zeros(512, dtype=np.float32),),
            kwargs={"language": "ru", "timestamps": t},
        )
        for t in (True, False, True, False)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert inner.most == 1
    assert sorted(inner.seen) == [False, False, True, True]


def test_serial_stt_runs_every_call_on_one_thread():
    # MLX binds a model's GPU stream to the thread that made it: a live session loads
    # Whisper in one thread and transcribes in another ("no Stream(gpu, 1) in current
    # thread"). So the shared engine is only ever touched by its own thread.
    class Recording(STTEngine):
        name = "recording"

        def __init__(self):
            self.threads: list[int] = []

        def load(self):
            self.threads.append(threading.get_ident())

        def transcribe(self, samples, *, language, prompt=None, timestamps=True):
            self.threads.append(threading.get_ident())
            return []

    inner = Recording()
    shared = SerialSTT(inner)
    callers = [threading.Thread(target=shared.load)] + [
        threading.Thread(
            target=shared.transcribe,
            args=(np.zeros(512, dtype=np.float32),),
            kwargs={"language": "ru"},
        )
        for _ in range(3)
    ]
    for t in callers:
        t.start()
        t.join()
    shared.transcribe(np.zeros(512, dtype=np.float32), language="ru")  # and this thread
    assert len(inner.threads) == 5 and len(set(inner.threads)) == 1
    assert inner.threads[0] != threading.get_ident()


def test_serial_stt_passes_errors_back_to_the_caller():
    class Broken(STTEngine):
        def transcribe(self, samples, *, language, prompt=None, timestamps=True):
            raise RuntimeError("model crashed")

    shared = SerialSTT(Broken())
    for _ in range(2):  # and keeps working after one
        with pytest.raises(RuntimeError, match="model crashed"):
            shared.transcribe(np.zeros(512, dtype=np.float32), language="ru")
