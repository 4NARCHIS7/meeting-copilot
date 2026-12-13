from meeting_copilot.kb.text import MAX_QUERY_TERMS, fts_document, fts_query, stems, words


def test_words_fold_case_and_yo():
    assert words("Ещё РАЗ, CI/CD!") == ["еще", "раз", "ci", "cd"]


def test_russian_word_forms_share_a_stem():
    assert len(set(stems("встреча встречи встречу встречей"))) == 1


def test_english_words_use_the_english_stemmer():
    assert stems("deployments deploying") == ["deploy", "deploy"]


def test_stop_words_and_single_letters_are_dropped():
    assert stems("и в на что это a the x") == []
    assert stems("версия 2") == ["верс", "2"]  # single digits are kept


def test_fts_document_is_space_separated_stems():
    assert fts_document("Перенесли релизы") == "перенесл релиз"


def test_fts_query_quotes_every_term():
    assert fts_query("Когда релиз?") == '"релиз"'
    assert fts_query("релиз дата") == '"релиз" OR "дат"'


def test_fts_query_neutralises_fts_syntax():
    query = fts_query('релиз" OR NEAR(* "дата) AND col:* ^x')
    # Operators became plain quoted words or disappeared; no bare operator survives.
    for part in query.split(" OR "):
        assert part.startswith('"') and part.endswith('"')
    assert "NEAR(" not in query and "*" not in query and ":" not in query


def test_fts_query_of_nothing_searchable_is_none():
    assert fts_query("и в на ?!") is None
    assert fts_query("") is None


def test_fts_query_limits_terms_and_deduplicates():
    query = fts_query(" ".join(f"слово{i}" for i in range(100)) + " слово1 слово1")
    assert query.count(" OR ") == MAX_QUERY_TERMS - 1


def test_stemming_from_many_threads_at_once_gives_the_right_stems():
    """Audit F02: one shared Snowball stemmer mixed up the words of parallel requests
    (wrong stems, IndexError) and lru_cache kept the wrong stems."""
    import sys
    import threading

    import snowballstemmer

    from meeting_copilot.kb.text import stem

    words_ = [f"встречами{i}" for i in range(1500)] + [f"deployments{i}" for i in range(1500)]
    ru, en = snowballstemmer.stemmer("russian"), snowballstemmer.stemmer("english")
    expected = {w: (ru if w[0] == "в" else en).stemWord(w) for w in words_}
    stem.cache_clear()
    errors, wrong = [], []

    def work(part):
        for w in part:
            try:
                if stem(w) != expected[w]:
                    wrong.append(w)
            except Exception as exc:  # noqa: BLE001 - any failure counts
                errors.append(exc)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads as often as possible
    try:
        threads = [threading.Thread(target=work, args=(words_[i::8],)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
        stem.cache_clear()
    assert errors == [] and wrong == []
