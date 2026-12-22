import time
from datetime import UTC, datetime, timedelta

from meeting_copilot.audio import Channel, load_tracks
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary
from meeting_copilot.stt.fake import FakeSTT
from meeting_copilot.transcripts import (
    StoredSegment,
    format_timestamp,
    load_segments,
    local_now,
    meeting_cards,
    save_meeting,
    transcribe_tracks,
    voice_cells,
)
from meeting_copilot.workspace import SHARED, sandbox_scope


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


def test_voice_cells_say_who_spoke_when():
    spans = [("me", 0.0, 4.0), ("them", 4.0, 8.0), ("me", 7.0, 8.0)]
    assert voice_cells(spans, 10.0, cells=10) == "mmmmtttb.."
    assert voice_cells([("mixed", 0.0, 5.0)], 10.0, cells=4) == "xx.."


def test_a_short_phrase_in_a_long_call_keeps_its_cell():
    assert voice_cells([("them", 1800.0, 1800.4)], 3600.0, cells=8) == "....t..."


def test_voice_cells_survive_odd_lengths():
    assert voice_cells([("me", 0.0, 1.0)], 0.0) == ""
    # A phrase may end a little after the recording's own length.
    assert voice_cells([("me", 9.0, 12.0)], 10.0, cells=5) == "....m"


def test_cards_cover_only_the_meetings_in_scope():
    conn = open_db(":memory:")
    ids = [
        save_meeting(
            conn,
            title="Встреча",
            source_name=None,
            duration_s=duration_s,
            stt_engine="fake",
            language="ru",
            segments=[StoredSegment(Channel.ME, 0.0, 2.0, "да", "да")],
            workspace=workspace,
        )
        for workspace, duration_s in ((SHARED, 4.0), ("a" * 32, 0.0), ("b" * 32, 4.0))
    ]
    cards = meeting_cards(conn, sandbox_scope("a" * 32))
    assert cards == {
        ids[0]: (None, "m" * 40 + "." * 40),
        ids[1]: (None, "m" * 80),  # no stored length: up to the last phrase
    }


def test_a_meeting_without_a_date_gets_this_machines_date_not_utcs(tmp_path, monkeypatch):
    """A file added at 19:30 west of Greenwich, when it is already tomorrow in UTC."""
    monkeypatch.setenv("TZ", "Etc/GMT+6")  # POSIX sign: UTC-6
    time.tzset()
    try:
        assert local_now().utcoffset() == timedelta(hours=-6)
        conn = open_db(tmp_path / "db.sqlite3")
        mid = save_meeting(
            conn,
            title="Планёрка",
            source_name="call.wav",
            duration_s=1.0,
            stt_engine="fake",
            language="ru",
            segments=[],
        )
    finally:
        monkeypatch.undo()
        time.tzset()
    (started,) = conn.execute("SELECT started_at FROM meetings WHERE id = ?", (mid,)).fetchone()
    assert started.endswith("-06:00")
    assert abs(datetime.fromisoformat(started) - datetime.now(UTC)) < timedelta(minutes=1)
