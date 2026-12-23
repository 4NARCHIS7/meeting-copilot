"""A phrase of two people is cut where the second one takes over (ADR 0014)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from test_capture_pipeline import LevelSTT, cat, make_capture, segment_events, wins
from test_speakers import ANNA, IRA, ME, OLEG, SR, TEXTS, LevelVoices, said

from meeting_copilot.audio import Channel, Track
from meeting_copilot.glossary import Glossary
from meeting_copilot.pinned import PinnedModel
from meeting_copilot.speakers import CallVoices, CamPlusPlus, Voices, load_speakers
from meeting_copilot.stt.base import Segment, STTEngine
from meeting_copilot.transcripts import transcribe_tracks
from meeting_copilot.turns import _FIRST, _STEP, SEGMENTATION, Segmentation

WINDOW_S = 10


class LevelTurns(LevelVoices):
    """Hears another person wherever the level changes from one voice to another."""

    def changes(self, samples: np.ndarray) -> list[int]:
        level = np.round(np.abs(samples), 2)
        return [int(i) + 1 for i in np.flatnonzero(np.diff(level)) if level[i] and level[i + 1]]


class LevelSession:
    """The segmentation model's answer for people who speak at different levels. In every
    window it numbers them anew, in the order they come."""

    def __init__(self, *args, **kwargs):
        self.windows = 0

    def run(self, _outputs, inputs):
        self.windows += 1
        audio = inputs["x"][0, 0]
        assert inputs["x"].shape == (1, 1, WINDOW_S * SR)
        scores = np.full((589, 7), -20.0, dtype=np.float32)
        people: list[float] = []
        for frame in range(len(scores)):
            level = round(float(audio[_FIRST + frame * _STEP]), 2)
            if level and level not in people:
                people.append(level)
            scores[frame, people.index(level) + 1 if level else 0] = 0.0
        return [scores[None]]


@pytest.fixture
def segmentation() -> Segmentation:
    model = Segmentation.__new__(Segmentation)
    model._session = LevelSession()
    return model


# ------------------------------------------------------------------- the model's answer


def seconds(changes: list[int]) -> list[float]:
    return [round(c / SR, 1) for c in changes]


def test_a_change_is_found_where_another_person_takes_over(segmentation):
    assert seconds(segmentation.changes(said((OLEG, 3.0), (ANNA, 2.0), (OLEG, 1.0)))) == [3.2, 5.2]
    assert segmentation.changes(said((OLEG, 5.0))) == []
    assert segmentation.changes(np.zeros(0, dtype=np.float32)) == []


def test_a_change_after_a_pause_is_in_the_middle_of_it(segmentation):
    pause = np.zeros(int(0.4 * SR), dtype=np.float32)
    phrase = np.concatenate([said((OLEG, 2.0)), pause, said((ANNA, 2.0))])
    assert seconds(segmentation.changes(phrase)) == [2.6]  # 2.2 to 3.0: with both paddings


def test_a_word_put_in_does_not_cut_the_phrase(segmentation):
    assert segmentation.changes(said((OLEG, 3.0), (ANNA, 0.3), (OLEG, 3.0))) == []


def test_a_long_phrase_is_heard_in_windows_and_each_change_is_found_once(segmentation):
    phrase = said((OLEG, 6.0), (ANNA, 5.0), (IRA, 3.5), (OLEG, 2.0))
    assert seconds(segmentation.changes(phrase)) == [6.2, 11.2, 14.7]
    assert segmentation._session.windows == 3


def test_a_cut_moves_out_of_a_word_into_the_gap_beside_it(segmentation):
    phrase = said((OLEG, 3.2), (ANNA, 2.0))  # the model hears the change at 3.4
    phrase[int(3.25 * SR) : int(3.3 * SR)] = 0.0
    [cut] = segmentation.changes(phrase)
    assert 3.25 * SR <= cut <= 3.3 * SR


# ------------------------------------------------------------------- cutting


def test_a_phrase_is_cut_only_between_different_voices():
    voices = Voices(LevelTurns())
    two = said((OLEG, 3.0), (ANNA, 2.0))
    cut = int(3.2 * SR)
    assert [(p.start, p.end) for p in voices.turns(two)] == [(0, cut), (cut, len(two))]

    class Nervous(LevelTurns):
        """Hears a change every second."""

        def changes(self, samples):
            return list(range(SR, len(samples), SR))

    one = said((OLEG, 5.0))
    assert [(p.start, p.end) for p in Voices(Nervous()).turns(one)] == [(0, len(one))]
    parts = Voices(Nervous()).turns(two)
    assert parts[0].start == 0 and parts[-1].end == len(two) and len(parts) > 1
    assert all(a.end == b.start for a, b in pairwise(parts))  # nothing is lost
    heard = [Voices(LevelTurns()).hear(two[p.start : p.end]) for p in parts]
    assert [p.heard.vector.tolist() for p in parts] == [h.vector.tolist() for h in heard]


# ------------------------------------------------------------------- a live call


def together(*people: tuple[float, int]) -> np.ndarray:
    """People who answer each other without a pause: (level, windows)…"""
    return cat(*(wins(n, level) for level, n in people), wins(30))


def test_a_phrase_of_two_people_becomes_a_line_for_each():
    engine = LevelSTT(TEXTS)
    session, capture = make_capture(engine, channels=[Channel.THEM], speakers=LevelTurns())
    capture.feed(Channel.THEM, together((OLEG, 180), (ANNA, 180)))
    capture.feed(Channel.THEM, together((IRA, 180)))
    result = capture.finish()

    assert [(s.who, s.text) for s in result] == [
        ("Собеседник 1", TEXTS[OLEG]),
        ("Собеседник 2", TEXTS[ANNA]),
        ("Собеседник 3", TEXTS[IRA]),
    ]
    assert result[0].t_end == result[1].t_start == pytest.approx(180 * 512 / SR, abs=0.01)
    assert session.segments == result
    finals = {i: text for i, final, _, text in segment_events(session) if final}
    assert finals[1] == TEXTS[OLEG]  # the line its drafts were on
    assert set(finals.values()) == {TEXTS[OLEG], TEXTS[ANNA], TEXTS[IRA]}
    stats = capture.stats.summary()
    assert stats["finals"] == 2 and stats["speaker_turns"] == 1


def test_a_part_without_words_is_no_line():
    texts = {OLEG: TEXTS[OLEG]}  # Anna laughed
    _, capture = make_capture(LevelSTT(texts), channels=[Channel.THEM], speakers=LevelTurns())
    capture.feed(Channel.THEM, together((ANNA, 60), (OLEG, 180)))
    assert [s.text for s in capture.finish()] == [TEXTS[OLEG]]
    assert capture.stats.turns == 0


def test_the_echo_of_two_people_is_one_phrase_of_the_microphone():
    texts = {**TEXTS, ME: f"{TEXTS[OLEG]} {TEXTS[ANNA]}"}
    session, capture = make_capture(LevelSTT(texts), speakers=LevelTurns())
    for channel, audio in (
        (Channel.THEM, together((OLEG, 60), (ANNA, 60))),
        (Channel.ME, together((ME, 120))),
    ):
        capture.feed(channel, audio)
    result = capture.finish()
    assert [s.text for s in result] == [TEXTS[OLEG], TEXTS[ANNA]]
    assert capture.stats.echoes == 1 and session.segments == result


def test_a_segmentation_model_that_fails_leaves_the_phrase_whole():
    class Broken(LevelTurns):
        def changes(self, samples):
            raise RuntimeError("no such operator")

    _, capture = make_capture(LevelSTT(TEXTS), channels=[Channel.THEM], speakers=Broken())
    capture.feed(Channel.THEM, together((OLEG, 60), (ANNA, 60)))
    assert [s.text for s in capture.finish()] == [TEXTS[ANNA]]  # the louder of the two
    assert capture.stats.failures == 0


# ------------------------------------------------------------------- a recording


class OnePhrase(STTEngine):
    """A recording is one phrase to it; a part of it gets the text of its level."""

    name = "one"
    supports_prompt = False

    def __init__(self, texts: dict[float, str]):
        self.parts = LevelSTT(texts)

    def transcribe(self, samples, *, language, prompt=None, timestamps=True):
        if timestamps:
            return [Segment(0.0, len(samples) / SR, "всё вместе")]
        return self.parts.transcribe(samples, language=language)


def test_a_phrase_of_a_recording_is_cut_too():
    audio = said((OLEG, 6.0), (ANNA, 6.0))
    tracks, empty = [Track(Channel.MIXED, audio)], Glossary.empty()

    def lines(texts):
        engine = OnePhrase(texts)
        return [
            (s.who, s.text)
            for s in transcribe_tracks(
                tracks, engine, language="ru", glossary=empty, speakers=LevelTurns()
            )
        ]

    assert lines(TEXTS) == [("Спикер 1", TEXTS[OLEG]), ("Спикер 2", TEXTS[ANNA])]
    assert lines({}) == [("Спикер", "всё вместе")]  # no words in the parts: as it was


# ------------------------------------------------------------------- the models' files


def test_without_the_segmentation_model_phrases_stay_whole(tmp_path, monkeypatch, caplog):
    def ensure(self, models_dir, *, download=None):
        if self is SEGMENTATION:
            raise self.error("cannot download it")
        (path := tmp_path / "voice.onnx").write_bytes(b"weights")
        return path

    monkeypatch.setattr(PinnedModel, "ensure", ensure)
    monkeypatch.setattr(CamPlusPlus, "__init__", lambda self, model: None)
    monkeypatch.setattr(CamPlusPlus, "embed", lambda self, samples: np.ones(1))
    voices = load_speakers(tmp_path)
    assert isinstance(voices, CallVoices) and voices.turns is None
    assert voices.changes(said((OLEG, 2.0), (ANNA, 2.0))) == []
    assert voices.embed(said((OLEG, 2.0))).tolist() == [1.0]
    assert "will not be cut" in caplog.text


def test_the_segmentation_model_is_warmed_up_when_loaded(tmp_path, monkeypatch):
    ort = type("ort", (), {"InferenceSession": LevelSession, "SessionOptions": type("O", (), {})})
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", ort)
    monkeypatch.setattr(PinnedModel, "check", lambda *args: None)
    (tmp_path / SEGMENTATION.filename).write_bytes(b"weights")
    model = Segmentation.load(tmp_path)
    assert model._session.windows == 1
    assert seconds(model.changes(said((OLEG, 3.0), (ANNA, 2.0)))) == [3.2]
