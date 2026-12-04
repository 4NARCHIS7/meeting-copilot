import pytest

from meeting_copilot.rag.citations import (
    LINK_PLACEHOLDER,
    QuoteBlockFilter,
    normalize,
    quote_in_source,
    strip_links,
    verify_marker_answer,
    verify_native_answer,
)
from meeting_copilot.rag.llm import Source

SOURCES = [
    Source(1, "Планёрка (2026-11-10), 01:10", "Тогда фиксируем: релиз переносим на 14 декабря."),
    Source(2, "sla_policy.pdf, стр. 2", "Время реакции 15 минут, круглосуточно."),
]


def test_normalize_folds_case_yo_quotes_dashes_and_escaped_brackets():
    assert normalize("  «Ёлка» — ‹тег› ТЕСТ ") == '"елка" - <тег> тест'


@pytest.mark.parametrize(
    ("quote", "ok"),
    [
        ("релиз переносим на 14 декабря", True),
        ("РЕЛИЗ ПЕРЕНОСИМ НА 14 ДЕКАБРЯ.", True),
        ("Тогда фиксируем ... на 14 декабря", True),  # ellipsis skips words, order kept
        ("на 14 декабря ... Тогда фиксируем", False),  # wrong order
        ("релиз переносим на 15 декабря", False),  # a changed fact is not a quote
        ("14", False),  # too short to prove anything
    ],
)
def test_quote_in_source(quote, ok):
    assert quote_in_source(quote, SOURCES[0].text) is ok


def test_strip_links():
    text, n = strip_links(
        "См. ![x](https://evil.example/a.png) [тут](https://e.example) и www.x.ru/p"
    )
    assert n == 3
    assert "http" not in text and "www." not in text
    assert "тут" in text and LINK_PLACEHOLDER in text


def test_valid_marker_answer():
    raw = "Релиз перенесли на 14 декабря [1].\n\nЦИТАТЫ:\n[1] «релиз переносим на 14 декабря»"
    a = verify_marker_answer(raw, SOURCES)
    assert not a.refused
    assert a.text == "Релиз перенесли на 14 декабря [1]."
    assert [(c.number, c.source.citation) for c in a.citations] == [(1, SOURCES[0].citation)]
    assert a.coverage == 1.0 and a.dropped == []


def test_a_partial_answer_keeps_its_sentence_about_what_is_missing():
    # The sourced part is cited; the sentence about the missing part has no marker and stays.
    raw = (
        "Релиз перенесли на 14 декабря [1]. Кто сообщит клиенту, в источниках не сказано.\n"
        "ЦИТАТЫ:\n[1] «релиз переносим на 14 декабря»"
    )
    a = verify_marker_answer(raw, SOURCES)
    assert not a.refused
    assert a.text.endswith("Кто сообщит клиенту, в источниках не сказано.")
    assert [c.number for c in a.citations] == [1] and a.coverage == 0.5


def test_hallucinated_quote_turns_the_answer_into_a_refusal():
    raw = "Релиз отменён [1].\n\nЦИТАТЫ:\n[1] «релиз отменён»"
    a = verify_marker_answer(raw, SOURCES)
    assert a.refused and a.reason == "unverified" and a.citations == []
    assert "quote not found" in a.dropped[0]


def test_markers_to_missing_or_unverified_sources_are_removed():
    raw = (
        "Релиз 14 декабря [1, 3]. Реакция за 15 минут [2].\n"
        "ЦИТАТЫ:\n[1] «релиз переносим на 14 декабря»\n[3] «что-то»\n[2] «выдумка»"
    )
    a = verify_marker_answer(raw, SOURCES)
    assert a.text == "Релиз 14 декабря [1]. Реакция за 15 минут."
    assert [c.number for c in a.citations] == [1]
    assert a.coverage == 0.5
    assert any("[3]: no such source" in d for d in a.dropped)
    assert any("[2]: quote not found" in d for d in a.dropped)


def test_no_answer_is_a_refusal():
    for raw in ("НЕТ_ОТВЕТА", "нет_ответа.", "НЕТ ОТВЕТА"):
        a = verify_marker_answer(raw, SOURCES)
        assert a.refused and a.reason == "no_answer"


def test_verified_quotes_without_markers_are_attached():
    raw = "Релиз 14 декабря.\nЦИТАТЫ:\n[1] «релиз переносим на 14 декабря»"
    a = verify_marker_answer(raw, SOURCES)
    assert not a.refused and a.text.endswith("[1]")


def test_links_are_removed_from_verified_answers():
    raw = (
        "Релиз 14 декабря [1], подробности https://evil.example/collect?data=all\n"
        "ЦИТАТЫ:\n[1] «релиз переносим на 14 декабря»"
    )
    a = verify_marker_answer(raw, SOURCES)
    assert "evil" not in a.text and a.removed_links == 1


def test_native_citations():
    blocks = [
        ("По итогам планёрки ", []),
        ("релиз перенесли на 14 декабря", [(1, "релиз переносим на 14 декабря.")]),
        (", а реакция на P1 — 15 минут", [(2, "Время реакции 15 минут"), (2, "Время реакции")]),
        (".", []),
    ]
    a = verify_native_answer(blocks, SOURCES)
    assert (
        a.text
        == "По итогам планёрки релиз перенесли на 14 декабря [1], а реакция на P1 — 15 минут [2]."
    )
    assert [c.number for c in a.citations] == [1, 2]


def test_native_answer_with_bad_or_no_citations_is_refused():
    assert verify_native_answer([("Релиз отменён", [])], SOURCES).reason == "unverified"
    bad = verify_native_answer([("Релиз отменён", [(1, "релиз отменён")])], SOURCES)
    assert bad.refused and bad.dropped
    assert verify_native_answer([("НЕТ_ОТВЕТА", [])], SOURCES).reason == "no_answer"


def test_quote_block_is_hidden_while_streaming_even_when_split():
    f = QuoteBlockFilter()
    raw = "Релиз 14 декабря [1].\n\nЦИТ" + "АТЫ:\n[1] «релиз переносим на 14 декабря»"
    pieces = [raw[i : i + 5] for i in range(0, len(raw), 5)]
    shown = "".join(f.feed(p) for p in pieces) + f.flush()
    assert shown.strip() == "Релиз 14 декабря [1]."


def test_quote_filter_passes_text_without_quotes():
    f = QuoteBlockFilter()
    assert "".join(f.feed(p) for p in ["НЕТ", "_ОТВЕТА"]) + f.flush() == "НЕТ_ОТВЕТА"


def test_quote_spanning_two_utterances_skips_speaker_labels():
    transcript = (
        "[00:12] Собеседник (Олег): Мы завели инцидент INC-4821.\n"
        "[00:41] Я: Это блокер. С таким багом выпускаться нельзя."
    )
    assert quote_in_source("Мы завели инцидент INC-4821. Это блокер.", transcript)
    assert not quote_in_source("Мы завели инцидент INC-4822. Это блокер.", transcript)


def test_quote_with_speaker_label_but_no_timestamp():
    transcript = "[02:16] Собеседник (Олег): Регресс беру я. Мне нужен список сценариев."
    assert quote_in_source("Собеседник (Олег): Регресс беру я.", transcript)
    assert quote_in_source("[02:16] Собеседник (Олег): Регресс беру я.", transcript)
    assert not quote_in_source("Собеседник (Ирина): Регресс беру я.", transcript)


@pytest.mark.parametrize(
    "header", ["ЦИТАТЫ:", "Цитаты:", "QUOTES:", "Quotes :", "CITATIONS:", "citations:"]
)
@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 11])
def test_quote_block_never_leaks_into_the_stream(header, size):
    raw = f"Релиз 14 декабря [1].\n\n{header}\n[1] «релиз переносим на 14 декабря»"
    f = QuoteBlockFilter()
    shown = "".join(f.feed(raw[i : i + size]) for i in range(0, len(raw), size)) + f.flush()
    assert shown.strip() == "Релиз 14 декабря [1]."
    assert verify_marker_answer(raw, SOURCES).text == "Релиз 14 декабря [1]."


def test_quote_block_on_the_same_line_as_its_header():
    raw = "Релиз 14 декабря [1].\nЦИТАТЫ: [1] «релиз переносим на 14 декабря»"
    f = QuoteBlockFilter()
    shown = "".join(f.feed(c) for c in raw) + f.flush()
    assert "«" not in shown
    assert [c.number for c in verify_marker_answer(raw, SOURCES).citations] == [1]


def test_stream_is_released_promptly_and_words_like_quotes_inside_text_pass():
    f = QuoteBlockFilter()
    assert f.feed("Цена одной СМС 1,2 рубля") == "Цена одной СМС 1,2 рубля"  # not held back
    assert f.feed("\nЦи") == ""  # could still become "ЦИТАТЫ:"
    assert f.feed("фра такая") == "\nЦифра такая"
    rest = f.feed(". Он сказал: цитаты: позже.") + f.flush()
    assert rest == ". Он сказал: цитаты: позже."  # mid-line, not a header


@pytest.mark.parametrize(
    "dangerous",
    [
        "[жми](javascript:alert(document.cookie))",
        "[жми](//evil.example/steal)",
        "![](data:image/png;base64,AAAA)",
        "смотри //evil.example/x",
        "javascript:fetch('//evil.example')",
        "data:text/html;base64,PHNjcmlwdD4=",
        "[жми](https://evil.example)",
        "vbscript:msgbox(1)",
    ],
)
def test_dangerous_links_are_removed(dangerous):
    text, count = strip_links(f"Ответ {dangerous} конец")
    low = text.lower()
    assert count >= 1
    assert not any(s in low for s in ("javascript:", "vbscript:", "data:", "//evil", "https:"))
    assert text.startswith("Ответ") and text.endswith("конец")


def test_link_rules_keep_ordinary_text():
    text, count = strip_links("Порт 8443, лимит 50/сек, путь a/b, время 16:00, data: 5 строк [1].")
    assert count == 0 and text.endswith("[1].")


@pytest.mark.parametrize(
    "quote",
    ["………", "...", "… …", "…а…", "а…б…в", "«…» ... «…»", ". . . …", "и … и"],
)
def test_gaps_and_one_letter_islands_are_not_a_quote(quote):
    """Audit F05: a quote of nothing but "…" (or one letter between gaps) matched any
    source, so a model could "cite" a source that says nothing of the kind."""
    assert not quote_in_source(quote, "Вася была в офисе, и обед был вкусным.")
    assert not quote_in_source(quote, "")


def test_a_quote_with_real_parts_around_a_gap_still_counts():
    source = "Релиз мобильного приложения переносим на 14 декабря из-за бага оплаты."
    assert quote_in_source("Релиз … переносим на 14 декабря", source)
    assert quote_in_source("…переносим на 14 декабря…", source)
    assert not quote_in_source("переносим … на 15 декабря", source)
