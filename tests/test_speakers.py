"""Voices told apart, with a model that hears nothing but how loud each sample is: every
person in a test speaks at a level of their own, so who said what is known exactly. How well
the real model does is measured, not tested: `mc bench-speakers` (docs/decisions/0013)."""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from itertools import pairwise

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_agent_api import LOOPBACK, LevelSTT, local, offline
from test_capture_pipeline import cat, make_capture, segment_events, wait_for, wins

from meeting_copilot.audio import Channel, Track
from meeting_copilot.bench.speakers import read_turns, score
from meeting_copilot.capture.vad import EnergyVAD
from meeting_copilot.cli import main
from meeting_copilot.config import load_settings
from meeting_copilot.glossary import Glossary
from meeting_copilot.kb.redact import redact_secrets
from meeting_copilot.pinned import PinnedModel
from meeting_copilot.rag.summary import Item, MeetingSummary, store_summary, stored_summary
from meeting_copilot.speakers import (
    NOISE_S,
    PADDING_S,
    CallVoices,
    CamPlusPlus,
    Heard,
    Voices,
    fbank,
    likeness,
    load_speakers,
)
from meeting_copilot.stt.base import Segment, STTEngine
from meeting_copilot.transcripts import (
    StoredSegment,
    load_segments,
    save_meeting,
    transcribe_tracks,
    with_speaker_named,
)

SR = 16_000
HEADERS = {"X-MC-Client": "web"}
OLEG, ANNA, IRA = 0.3, 0.5, 0.7


class LevelVoices:
    """One axis per level: a phrase two people share is a mix of their vectors."""

    name = "levels"

    def __init__(self):
        self.runs = 0

    def embed(self, samples: np.ndarray) -> np.ndarray:
        self.runs += 1
        tenths = np.round(np.abs(samples) * 10).astype(int)
        shares = np.bincount(tenths, minlength=11)[1:11].astype(float)
        return shares / (np.linalg.norm(shares) + 1e-9)

    def changes(self, samples: np.ndarray) -> list[int]:
        return []


def said(*parts: tuple[float, float]) -> np.ndarray:
    """(level, seconds of speech)…, with the padding a phrase has."""
    speech = [np.full(int(s * SR), level, dtype=np.float32) for level, s in parts]
    pad = np.zeros(int(PADDING_S / 2 * SR), dtype=np.float32)
    return np.concatenate([pad, *speech, pad])


def heard_by(voices: Voices, *phrases: np.ndarray) -> list[str | None]:
    for i, samples in enumerate(phrases):
        voices.add(i, samples)
    return [voices.labels()[i] for i in range(len(phrases))]


# ------------------------------------------------------------------- telling apart


def test_three_people_keep_their_numbers_through_the_call():
    voices = Voices(LevelVoices())
    turns = [OLEG, ANNA, IRA, OLEG, IRA, ANNA, ANNA, OLEG]
    labels = heard_by(voices, *(said((who, 5.0)) for who in turns))
    assert labels == ["1", "2", "3", "1", "3", "2", "2", "1"]
    assert voices.count == 3


def test_one_person_has_no_number():
    voices = Voices(LevelVoices())
    assert heard_by(voices, said((OLEG, 6.0)), said((OLEG, 6.0))) == [None, None]
    assert voices.count == 1


def test_a_voice_gets_its_number_after_it_said_enough_and_its_first_phrases_too():
    voices = Voices(LevelVoices())
    voices.add(1, said((OLEG, 6.0)))
    voices.add(2, said((ANNA, 3.0)))  # who is this? a noise, perhaps
    assert voices.labels() == {1: None, 2: None}
    voices.add(3, said((ANNA, 3.0)))
    assert voices.labels() == {1: "1", 2: "2", 3: "2"}


def test_a_short_phrase_joins_a_voice_but_never_starts_one():
    voices = Voices(LevelVoices())
    labels = heard_by(
        voices,
        said((OLEG, 6.0)),
        said((ANNA, 6.0)),
        said((ANNA, 0.5)),  # «да»
        said((IRA, 1.0)),  # like nobody so far, and too short to be somebody new
        np.zeros(100, dtype=np.float32),  # no phrase at all
    )
    assert labels == ["1", "2", "2", None, None]


def test_a_phrase_of_two_people_is_not_a_third_one():
    voices = Voices(LevelVoices())
    labels = heard_by(voices, said((OLEG, 6.0)), said((ANNA, 6.0)), said((OLEG, 5.0), (ANNA, 5.0)))
    assert labels[:2] == ["1", "2"] and labels[2] in {"1", "2"}  # the closest, not "3"
    assert voices.count == 2


def test_one_person_who_started_as_two_voices_becomes_one_again():
    class Drifting:
        """The first two phrases do not look alike, the third resembles both."""

        name = "drifting"

        def embed(self, samples):
            return {3: np.array([1.0, 0.0]), 5: np.array([0.0, 1.0])}.get(
                round(float(np.abs(samples).max()) * 10), np.array([0.6, 0.8])
            )

    voices = Voices(Drifting())
    voices.add(1, said((0.3, 5.0)))
    voices.add(2, said((0.5, 5.0)))
    assert voices.labels() == {1: "1", 2: "2"}
    for i in range(3, 9):
        voices.add(i, said((0.7, 10.0)))
    assert voices.count == 1
    assert set(voices.labels().values()) == {None}  # one person again: no number


def test_a_draft_is_guessed_and_leaves_no_trace():
    voices = Voices(LevelVoices())
    draft = voices.hear(said((ANNA, 2.0)))
    assert voices.guess(draft) is None  # nobody is known yet
    voices.add(1, said((OLEG, 6.0)))
    voices.add(2, said((ANNA, 6.0)))
    assert voices.guess(draft) == "2"
    assert voices.guess(voices.hear(said((IRA, 2.0)))) is None
    assert set(voices.labels()) == {1, 2}


def test_likeness_of_one_person_does_not_depend_on_how_long_they_spoke():
    """The words of a phrase are noise in its vector, the more so the shorter it is: the
    plain cosine falls to a half where the likeness stays about 1."""
    rng = np.random.default_rng(6)
    person = np.zeros(512)
    person[0] = 1.0

    def phrase(seconds: float) -> Heard:
        words = rng.normal(size=512) / math.sqrt(512) * math.sqrt(NOISE_S / seconds)
        return Heard((person + words) * seconds, seconds)

    for seconds in (1.0, 3.0, 10.0):
        pairs = [(phrase(seconds), phrase(seconds)) for _ in range(200)]
        assert np.mean([likeness(a, b) for a, b in pairs]) == pytest.approx(1, abs=0.03)


# ------------------------------------------------------------------- the model


def test_the_filterbank_is_kaldis():
    """Values of kaldi-native-fbank 1.22 for the same signal ("povey" window, no dither)."""
    t = np.arange(8000) / SR
    signal = 0.3 * np.sin(2 * np.pi * (200 + 3000 * t) * t) + 0.1 * np.sin(2 * np.pi * 150 * t)
    frames = fbank(signal.astype(np.float32))
    assert frames.shape == (48, 80) and frames.dtype == np.float32
    expected = {
        0: [-6.933, 1.563, -15.942, -15.942],
        20: [-7.989, -11.149, -7.346, -15.942],
        47: [-7.907, -11.300, -13.478, -15.942],
    }
    for frame, values in expected.items():
        assert frames[frame, [0, 10, 40, 79]].tolist() == pytest.approx(values, abs=0.005)
    assert fbank(np.zeros(10, dtype=np.float32)).shape == (1, 80)


def test_without_its_model_a_transcript_has_no_speakers(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(PinnedModel, "_download", offline)
    assert load_speakers(tmp_path) is None
    assert "cannot download CAM++" in caplog.text
    (tmp_path / "models" / "campplus_voxceleb_16k.onnx").write_bytes(b"something else")
    assert load_speakers(tmp_path) is None  # never run


def test_the_model_gets_the_sound_without_its_loudness(monkeypatch):
    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, _outputs, inputs):
            self.seen = inputs["x"]
            return [np.array([[3.0, 4.0]], dtype=np.float32)]

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        type("ort", (), {"InferenceSession": Session, "SessionOptions": type("O", (), {})}),
    )
    monkeypatch.setattr(PinnedModel, "check", lambda *args: None)
    model = CamPlusPlus(b"weights")
    noise = np.random.default_rng(1).normal(size=SR).astype(np.float32) / 10
    assert model.embed(noise).tolist() == pytest.approx([0.6, 0.8])
    loud, _ = model._session.seen, model.embed(noise / 4)
    assert loud.shape == (1, 98, 80)
    np.testing.assert_allclose(model._session.seen, loud, atol=1e-3)


def test_the_slow_first_run_is_over_before_a_call(tmp_path, monkeypatch):
    runs: list[int] = []
    (weights := tmp_path / "model.onnx").write_bytes(b"weights")
    monkeypatch.setattr(PinnedModel, "ensure", lambda *args, **kw: weights)
    monkeypatch.setattr(CamPlusPlus, "__init__", lambda self, model: None)
    monkeypatch.setattr(CamPlusPlus, "embed", lambda self, samples: runs.append(len(samples)))
    assert load_speakers(tmp_path) is not None
    assert runs == [SR]


# ------------------------------------------------------------------- a live call


def turn(level: float, windows: int = 170) -> np.ndarray:
    """5.4 s of speech and the silence that ends the phrase."""
    return cat(wins(windows, level), wins(30))


def speaker_events(session) -> list[tuple[int, bool, str | None]]:
    return [
        (e.data["id"], e.data["final"], e.data["speaker"])
        for e in session.events
        if e.type == "segment"
    ]


ME = 0.9
TEXTS = {OLEG: "релиз в четверг", ANNA: "тесты готовы", IRA: "макеты завтра", ME: "понял вас"}


def test_a_call_says_who_speaks_and_names_the_earlier_phrases_when_it_knows():
    model = LevelVoices()
    session, capture = make_capture(LevelSTT(TEXTS), speakers=model)
    capture.feed(Channel.THEM, turn(OLEG))
    capture.feed(Channel.ME, cat(turn(ME), turn(ME)))  # one person: no number
    capture.feed(Channel.THEM, turn(ANNA))
    capture.feed(Channel.THEM, turn(IRA, 40))  # 1.3 s: nobody knows who
    result = capture.finish()

    assert [(s.who, s.text) for s in result if s.channel is Channel.THEM] == [
        ("Собеседник 1", "релиз в четверг"),
        ("Собеседник 2", "тесты готовы"),
        ("Собеседник", "макеты завтра"),
    ]
    assert [s.who for s in result if s.channel is Channel.ME] == ["Я", "Я"]
    assert session.segments == result  # what is saved, summarized and answered from
    finals = [e for e in speaker_events(session) if e[1]]
    assert (1, True, None) in finals and finals.index((1, True, None)) < finals.index(
        (1, True, "1")
    )  # the first phrase came without a speaker, then again with one
    texts = {i: text for i, final, _, text in segment_events(session) if final}
    assert texts[1] == "релиз в четверг"  # the same words both times
    assert session.word_count == sum(len(s.text.split()) for s in result)
    stats = capture.stats.summary()
    assert stats["speakers"] == 2 and stats["finals"] == 5


def test_a_draft_says_who_speaks_once_the_voices_are_known():
    session, capture = make_capture(
        LevelSTT(TEXTS), channels=[Channel.THEM], speakers=LevelVoices()
    )
    capture.feed(Channel.THEM, cat(turn(OLEG), turn(ANNA)))
    wait_for(lambda: capture.stats.finals == 2)
    capture.feed(Channel.THEM, wins(80, OLEG))  # 2.6 s and still talking
    wait_for(lambda: (3, False, "1") in speaker_events(session))
    capture.finish()


def test_the_text_does_not_wait_for_a_voice_model_that_fails():
    class Broken:
        name = "broken"

        def embed(self, samples):
            raise RuntimeError("no such operator")

        def changes(self, samples):
            return []

    session, capture = make_capture(LevelSTT(TEXTS), channels=[Channel.THEM], speakers=Broken())
    capture.feed(Channel.THEM, turn(OLEG))
    assert [(s.who, s.text) for s in capture.finish()] == [("Собеседник", "релиз в четверг")]
    assert capture.stats.failures == 0
    assert not [e for e in session.events if e.type == "notice"]


def test_the_agent_hears_that_people_will_not_be_told_apart(isolated_env, monkeypatch):
    from test_agent_api import AGENT, URL, start, stop

    monkeypatch.setattr(PinnedModel, "_download", offline)
    _, app = local(isolated_env, speakers=True)
    with TestClient(app, client=LOOPBACK).websocket_connect(URL, headers=dict(AGENT)) as ws:
        session = app.state.hub.get(start(ws)["session"])
        stop(ws)
    notices = [e.data["message"] for e in session.events if e.type == "notice"]
    assert notices == [
        "Собеседники не различаются: модель голосов не загрузилась (подробности в логе сервера)"
    ]


# ------------------------------------------------------------------- a recording


class TurnsSTT(STTEngine):
    """Finds the turns by their level, as an engine finds the phrases of a recording."""

    name = "turns"
    supports_prompt = False

    def transcribe(self, samples, *, language, prompt=None, timestamps=True):
        edges = np.flatnonzero(np.diff(samples, prepend=-1.0, append=-1.0))
        return [Segment(a / SR, b / SR, f"фраза {i}") for i, (a, b) in enumerate(pairwise(edges))]


def test_the_people_of_a_recording_are_told_apart_except_the_users_channel():
    audio = np.concatenate([np.full(int(6 * SR), who, np.float32) for who in (OLEG, ANNA, OLEG)])
    engine, empty = TurnsSTT(), Glossary.empty()
    tracks = [Track(Channel.MIXED, audio)]
    segments = transcribe_tracks(
        tracks, engine, language="ru", glossary=empty, speakers=LevelVoices()
    )
    assert [s.who for s in segments] == ["Спикер 1", "Спикер 2", "Спикер 1"]
    mine = transcribe_tracks(
        [Track(Channel.ME, audio)], engine, language="ru", glossary=empty, speakers=LevelVoices()
    )
    assert {s.who for s in mine} == {"Я"}
    plain = transcribe_tracks(tracks, engine, language="ru", glossary=empty)
    assert {s.who for s in plain} == {"Спикер"}


# ------------------------------------------------------------------- names


@pytest.mark.parametrize(
    ("speaker", "text", "expected"),
    [
        ("2", "Собеседник 2 готовит тесты.", "Олег готовит тесты."),
        ("2", "Поручили Собеседнику 2 и ждём", "Поручили Собеседнику 2 (Олег) и ждём"),
        ("2", "Собеседник 21, собеседник без номера", "Собеседник 21, собеседник без номера"),
        (None, "Собеседник обещал отчёт", "Олег обещал отчёт"),
        (None, "Собеседник (Анна) и Собеседник 2", "Собеседник (Анна) и Собеседник 2"),
        ("Анна", "Анна обещала отчёт", "Анна обещала отчёт"),  # maybe another Анна
    ],
)
def test_a_name_in_a_text_about_the_meeting(speaker, text, expected):
    assert with_speaker_named(text, Channel.THEM, speaker, "Олег") == expected


def meeting_of_two(root, **overrides):
    """A stored call: «Я», two voices and a short phrase nobody is known to have said."""
    _, app = local(root, github_repo="me/project", **overrides)
    lines = [
        (Channel.ME, None, "Кто проверит отчёт?"),
        (Channel.THEM, "1", "Релиз переносим на четверг"),
        (Channel.THEM, "2", "Я проверю отчёт до среды"),
        (Channel.THEM, None, "Угу"),
    ]
    segments = [
        StoredSegment(ch, i * 5.0, i * 5.0 + 4, text, text, who)
        for i, (ch, who, text) in enumerate(lines)
    ]
    ctx = app.state.ctx
    with ctx.db() as conn:
        meeting_id = save_meeting(
            conn, title="Планёрка", source_name=None, duration_s=20, stt_engine="fake",
            language="ru", segments=segments, workspace="local",
        )  # fmt: skip
        summary = MeetingSummary(
            points=["Собеседник 1 перенёс релиз", "Собеседнику 2 поручили отчёт"],
            decisions=[Item("Собеседник 1: релиз в четверг", "Релиз переносим на четверг", 5.0)],
            action_items=[
                Item("проверить отчёт", "Я проверю отчёт до среды", 10.0, "Собеседник 2", "среда")
            ],
        )
        store_summary(conn, meeting_id, summary, workspace="local")
    return app, TestClient(app, base_url="http://localhost", headers=HEADERS), meeting_id


def test_a_named_voice_is_named_everywhere(isolated_env):
    _, client, meeting_id = meeting_of_two(isolated_env)
    issues = client.post(f"/api/meetings/{meeting_id}/issues/drafts").json()
    assert "Собеседник 2" in json_text(issues)

    named = {"channel": "them", "speaker": "2", "name": "  Олег   Попов "}
    answer = client.post(f"/api/meetings/{meeting_id}/speakers", json=named)
    assert answer.status_code == 200 and answer.json() == {"phrases": 1}

    meeting = client.get(f"/api/meetings/{meeting_id}").json()
    assert [s["speaker"] for s in meeting["segments"]] == [None, "1", "Олег Попов", None]
    summary = meeting["summary"]
    assert summary["points"] == [
        "Собеседник 1 перенёс релиз",
        "Собеседнику 2 (Олег Попов) поручили отчёт",
    ]
    assert summary["action_items"][0]["owner"] == "Олег Попов"
    drafts = client.get(f"/api/meetings/{meeting_id}/issues").json()
    assert "Собеседник 2" not in json_text(drafts) and "Олег Попов" in json_text(drafts)
    # The same task: preparing the drafts again makes no second one.
    again = client.post(f"/api/meetings/{meeting_id}/issues/drafts").json()
    assert len(again["issues"]) == 1

    hits = client.post("/api/search", json={"query": "кто проверит отчёт Попов"}).json()["hits"]
    assert "Собеседник (Олег Попов): Я проверю отчёт" in json_text(hits)
    export = client.get(f"/api/meetings/{meeting_id}/export").text
    assert "**Собеседник (Олег Попов)**: Я проверю отчёт" in export
    assert "**Собеседник 1**: Релиз" in export


def json_text(data) -> str:
    return json.dumps(data, ensure_ascii=False)


def test_two_voices_with_one_name_are_one_person(isolated_env):
    app, client, meeting_id = meeting_of_two(isolated_env)
    url = f"/api/meetings/{meeting_id}/speakers"
    for speaker in ("1", "2"):
        body = {"channel": "them", "speaker": speaker, "name": "Олег"}
        assert client.post(url, json=body).status_code == 200
    with app.state.ctx.db() as conn:
        assert [s.speaker for s in load_segments(conn, meeting_id)] == [None, "Олег", "Олег", None]
        assert stored_summary(conn, meeting_id).points[0] == "Олег перенёс релиз"


@pytest.mark.parametrize(
    ("body", "status", "detail"),
    [
        ({"channel": "them", "speaker": "2", "name": " "}, 422, "Введите имя"),
        ({"channel": "them", "speaker": "2", "name": "я" * 41}, 422, "длиннее 40"),
        ({"channel": "them", "speaker": "2", "name": "7"}, 422, "не может быть числом"),
        ({"channel": "them", "speaker": "2", "name": "Олег: да"}, 422, "двоеточие"),
        ({"channel": "them", "speaker": "9", "name": "Олег"}, 404, "участника"),
        ({"channel": "them", "speaker": None, "name": "Олег"}, 409, "разные люди"),
        ({"channel": "me", "speaker": None, "name": "Олег"}, 422, None),
    ],
)
def test_a_name_that_cannot_be_given(isolated_env, body, status, detail):
    app, client, meeting_id = meeting_of_two(isolated_env)
    answer = client.post(f"/api/meetings/{meeting_id}/speakers", json=body)
    assert answer.status_code == status
    if detail is not None:
        assert detail in answer.json()["detail"]
    with app.state.ctx.db() as conn:
        assert [s.speaker for s in load_segments(conn, meeting_id)] == [None, "1", "2", None]


def test_a_failed_rename_changes_nothing(isolated_env, monkeypatch):
    from meeting_copilot.api import meetings

    def broken(*args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(meetings, "rename_in_drafts", broken)
    app, client, meeting_id = meeting_of_two(isolated_env)
    body = {"channel": "them", "speaker": "1", "name": "Олег"}
    with pytest.raises(sqlite3.OperationalError):
        client.post(f"/api/meetings/{meeting_id}/speakers", json=body)
    with app.state.ctx.db() as conn:
        assert load_segments(conn, meeting_id)[1].speaker == "1"
        assert stored_summary(conn, meeting_id).points[0] == "Собеседник 1 перенёс релиз"


def test_who_is_shown_as_it_is_quoted():
    line = StoredSegment(Channel.THEM, 0, 1, "", "", "Олег")
    assert line.who == redact_secrets(line.who) == "Собеседник (Олег)"


# ------------------------------------------------------------------- the measurement


def test_the_score_counts_speech_credited_to_somebody_else():
    turns = [(0.0, 10.0, "О"), (10.0, 20.0, "А"), (18.0, 20.0, "О"), (30.0, 32.0, "И")]
    phrases = [(0, 10 * SR, "1"), (10 * SR, 20 * SR, "2"), (30 * SR, 32 * SR, None)]
    s = score(phrases, turns)
    assert (s.voices, s.people, s.speech_s) == (2, 2, 22.0)
    assert s.error == pytest.approx(2 / 22) and s.unlabelled == pytest.approx(2 / 22)
    assert s.floor == 0 and s.phrases_right == pytest.approx(2 / 3)
    # One person taken for two: only one of the two labels can be right.
    split = score([(0, 5 * SR, "1"), (5 * SR, 10 * SR, "3"), (10 * SR, 20 * SR, "2")], turns)
    assert split.error == pytest.approx(5 / 20) and split.voices == 3
    with pytest.raises(ValueError, match="no speech"):
        score(phrases, [(100.0, 101.0, "О")])


def test_who_spoke_when_is_read_from_rttm_and_csv(tmp_path):
    rttm, table = tmp_path / "a.rttm", tmp_path / "a.csv"
    rttm.write_text("SPEAKER a 1 1.50 2.00 <NA> <NA> FEE005 <NA> <NA>\n")
    table.write_text("start,end,speaker\n1.5,3.5,FEE005\n")
    assert read_turns(rttm) == read_turns(table) == [(1.5, 3.5, "FEE005")]


def test_the_benchmark_command(isolated_env, monkeypatch, capsys):
    from conftest import write_wav

    from meeting_copilot.capture import vad

    monkeypatch.setattr(vad.SileroVAD, "load", lambda path: EnergyVAD())
    monkeypatch.setattr(CallVoices, "load", lambda path: LevelVoices())
    audio = write_wav(isolated_env / "talk.wav", [cat(turn(OLEG), turn(ANNA))], SR)
    reference = isolated_env / "talk.csv"
    reference.write_text("start,end,speaker\n0,5.4,О\n6.4,11.8,А\n")
    args = ["bench-speakers", "--audio", str(audio), "--reference", str(reference)]
    assert main(args) == 0
    assert "wrong person 0.0%" in (out := capsys.readouterr().out) and "voices 2 for 2" in out
    assert main([*args, "--audio", str(audio)]) == 2


def test_settings_turn_it_off(isolated_env):
    assert load_settings(speakers=True).speakers and not load_settings().speakers  # conftest
