"""The text transcript format both ways, and audio left behind by jobs that never ran."""

from __future__ import annotations

from meeting_copilot.audio import Channel
from meeting_copilot.jobs import remove_orphan_uploads
from meeting_copilot.transcripts import StoredSegment, format_transcript, parse_transcript


def test_a_formatted_transcript_parses_back():
    segments = [
        StoredSegment(Channel.ME, 5.4, 12.0, "Всем привет.", "Всем привет."),
        StoredSegment(Channel.THEM, 12.0, 20.0, "По релизу:\nвсё в силе", "x", "Олег"),
        StoredSegment(Channel.MIXED, 3725.0, 3730.0, "Итого", "Итого"),
    ]
    text = format_transcript("Планёрка", segments, date="2026-12-13")
    parsed = parse_transcript(text, default_title="?")
    assert (parsed.title, parsed.date) == ("Планёрка", "2026-12-13")
    assert [(s.channel, s.speaker, s.t_start, s.text) for s in parsed.segments] == [
        (Channel.ME, None, 5.0, "Всем привет."),
        (Channel.THEM, "Олег", 12.0, "По релизу: всё в силе"),
        (Channel.MIXED, None, 3725.0, "Итого"),
    ]


def test_leftover_uploads_are_removed_at_start(tmp_path):
    assert remove_orphan_uploads(tmp_path) == 0  # no folder yet
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "a.m4a").write_bytes(b"audio")
    (uploads / "b.wav").write_bytes(b"audio")
    assert remove_orphan_uploads(tmp_path) == 2
    assert list(uploads.iterdir()) == []
