import numpy as np
import pytest

from meeting_copilot.audio import SAMPLE_RATE
from meeting_copilot.stt import create_engine, is_hallucination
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
    with pytest.raises(ValueError):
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
