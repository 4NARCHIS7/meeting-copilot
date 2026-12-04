from meeting_copilot.audio import Channel, load_tracks
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary
from meeting_copilot.stt.fake import FakeSTT
from meeting_copilot.transcripts import (
    StoredSegment,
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


def test_parse_transcript_reads_title_date_labels_and_names():
    from meeting_copilot.transcripts import parse_transcript

    parsed = parse_transcript(
        "# Планёрка\ndate: 2026-11-10\n\n"
        "[00:05] Я: Привет.\n"
        "[00:12] Собеседник (Олег): Релиз\nпереносим.\n"
        "[1:02:03] Спикер: Итоги.\n",
        default_title="file",
    )
    assert (parsed.title, parsed.date) == ("Планёрка", "2026-11-10")
    a, b, c = parsed.segments
    assert (a.channel, a.t_start, a.t_end, a.speaker) == (Channel.ME, 5, 12, None)
    assert (b.channel, b.speaker, b.text) == (Channel.THEM, "Олег", "Релиз переносим.")
    assert (c.channel, c.t_start, c.t_end) == (Channel.MIXED, 3723, 3728)


def test_parse_transcript_rejects_unknown_labels_and_stray_text():
    import pytest

    from meeting_copilot.transcripts import parse_transcript

    with pytest.raises(ValueError, match="label"):
        parse_transcript("[00:01] Робот: бип", default_title="x")
    with pytest.raises(ValueError, match="before the first"):
        parse_transcript("просто текст", default_title="x")


def test_a_live_meeting_is_saved_as_live(tmp_path):
    conn = open_db(tmp_path / "db.sqlite3")
    seg = StoredSegment(Channel.ME, 0.0, 1.0, "привет", "привет")
    mid = save_meeting(
        conn,
        title="Звонок",
        source_name=None,
        duration_s=1.0,
        stt_engine="fake",
        language="ru",
        segments=[seg],
        source="live",
    )
    assert conn.execute("SELECT source FROM meetings WHERE id = ?", (mid,)).fetchone()[0] == "live"
