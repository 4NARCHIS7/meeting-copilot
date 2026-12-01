from meeting_copilot.audio import Channel
from meeting_copilot.kb.chunking import (
    MAX_WORDS,
    chunk_markdown,
    chunk_meeting,
    chunk_pages,
    chunk_plain_text,
    pack,
)
from meeting_copilot.transcripts import StoredSegment


def seg(t: float, text: str, channel=Channel.ME, speaker=None, length=10.0) -> StoredSegment:
    return StoredSegment(channel, t, t + length, text, text, speaker)


def words(n: int, word: str = "слово") -> str:
    return " ".join([word] * n)


def test_pack_respects_target_and_max():
    blocks = pack([words(60)] * 6, target=150, max_words=220)
    sizes = [len(b.split()) for b in blocks]
    assert sizes == [180, 180]  # 3 paragraphs reach the target, the 4th starts a new block


def test_pack_splits_a_huge_paragraph():
    blocks = pack([words(500)])
    assert all(len(b.split()) <= MAX_WORDS for b in blocks)
    assert sum(len(b.split()) for b in blocks) == 500


def test_meeting_chunks_carry_time_range_labels_and_context():
    segments = [
        seg(0, "Привет всем", Channel.ME),
        seg(10, "Релиз переносим", Channel.THEM, speaker="Олег"),
    ]
    (chunk,) = chunk_meeting(segments, context="Планёрка (2026-11-10)")
    assert chunk.text == "[00:00] Я: Привет всем\n[00:10] Собеседник (Олег): Релиз переносим"
    assert (chunk.t_start, chunk.t_end) == (0, 20)
    assert chunk.search_text.startswith("Планёрка (2026-11-10)\n")
    assert "[00:10]" not in chunk.search_text  # timestamps are not searchable words


def test_meeting_windows_overlap_by_one_short_segment():
    segments = [seg(i * 10, words(40, f"тема{i}")) for i in range(8)]  # 320 words
    chunks = chunk_meeting(segments, context="ctx", target=150, max_words=220)
    assert len(chunks) >= 2
    first_last_line = chunks[0].text.splitlines()[-1]
    assert chunks[1].text.splitlines()[0] == first_last_line
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_empty_meeting_has_no_chunks():
    assert chunk_meeting([], context="ctx") == []


def test_markdown_sections_and_code_blocks():
    text = (
        "# Гайд\n\nВступление.\n\n## Деплой\n\nКак деплоить.\n\n"
        "```bash\n# это комментарий, а не заголовок\nhelm upgrade\n```\n\n"
        "### Откат\n\nhelm rollback.\n\n## Мониторинг\n\nGrafana.\n"
    )
    chunks = chunk_markdown(text, context="guide.md")
    assert [c.section for c in chunks] == [
        "Гайд",
        "Гайд › Деплой",
        "Гайд › Деплой › Откат",
        "Гайд › Мониторинг",
    ]
    assert "это комментарий" in chunks[1].text
    assert chunks[2].search_text.startswith("guide.md › Гайд › Деплой › Откат\n")


def test_plain_text_joins_wrapped_lines():
    (chunk,) = chunk_plain_text("Первая строка\nпродолжение.\n\nВторой абзац.", context="a.txt")
    assert chunk.text == "Первая строка продолжение.\n\nВторой абзац."
    assert chunk.section is None and chunk.page is None


def test_pdf_chunks_never_cross_pages():
    chunks = chunk_pages(["Страница один.", "", "Страница три."], context="doc.pdf")
    assert [(c.page, c.text) for c in chunks] == [(1, "Страница один."), (3, "Страница три.")]
    assert chunks[1].search_text.startswith("doc.pdf, стр. 3\n")
