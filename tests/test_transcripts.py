from meeting_copilot.audio import Channel, load_tracks
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary
from meeting_copilot.stt.fake import FakeSTT
from meeting_copilot.transcripts import (
    format_timestamp,
    load_segments,
    save_meeting,
    transcribe_tracks,
)


def test_two_channels_interleave_by_time_and_glossary_is_applied(stereo_wav, glossary_file):
    tracks = load_tracks(stereo_wav, split_stereo=True)
    engine = FakeSTT(script=["запускаем в кубернетис"], segment_s=4.0)
    segments = transcribe_tracks(
        tracks, engine, language="ru", glossary=Glossary.load(glossary_file)
    )
    assert [s.channel for s in segments[:2]] == [Channel.ME, Channel.THEM]
    assert [s.t_start for s in segments] == sorted(s.t_start for s in segments)
    assert segments[0].text == "запускаем в Kubernetes"
    assert segments[0].text_raw == "запускаем в кубернетис"
    assert segments[0].label == "Я" and segments[1].label == "Собеседник"


def test_prompt_is_passed_only_to_engines_that_support_it(mono_wav, glossary_file):
    tracks = load_tracks(mono_wav)
    glossary = Glossary.load(glossary_file)

    with_prompt = FakeSTT()
    transcribe_tracks(tracks, with_prompt, language="ru", glossary=glossary)
    assert "Kubernetes" in with_prompt.calls[0]["prompt"]

    without_prompt = FakeSTT()
    without_prompt.supports_prompt = False
    transcribe_tracks(tracks, without_prompt, language="ru", glossary=glossary)
    assert without_prompt.calls[0]["prompt"] is None


def test_meeting_roundtrip(stereo_wav):
    conn = open_db(":memory:")
    tracks = load_tracks(stereo_wav, split_stereo=True)
    segments = transcribe_tracks(tracks, FakeSTT(), language="ru", glossary=Glossary.empty())
    mid = save_meeting(
        conn,
        title="Планёрка",
        source_name="call.wav",
        duration_s=12.0,
        stt_engine="fake",
        language="ru",
        segments=segments,
    )
    assert load_segments(conn, mid) == segments
    row = conn.execute("SELECT title, source, source_name FROM meetings").fetchone()
    assert tuple(row) == ("Планёрка", "file", "call.wav")


def test_format_timestamp():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(75.9) == "01:15"
    assert format_timestamp(3725) == "1:02:05"
