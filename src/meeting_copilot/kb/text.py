"""Words, stems and stop words for full-text search over mixed Russian / English text.

SQLite FTS5 has no Russian stemmer, so "встреча", "встречи" and "встречу" would be three
different words. We store Snowball stems instead: Cyrillic words go through the Russian
stemmer, Latin words through the English one ("deployments" -> "deploy").
"""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

_WORD = re.compile(r"\w+", re.UNICODE)
_CYRILLIC = re.compile(r"[а-я]")

_RU = snowballstemmer.stemmer("russian")
_EN = snowballstemmer.stemmer("english")

# Function words that match almost every chunk and only add noise to an OR query.
_STOP_WORDS_TEXT = """
    а без более бы был была были было быть в вам вас ведь весь во вот все всего всех вы где
    да даже для до его ее ей ему если есть еще же за здесь и из или им их к как когда кто ли
    либо мне может мы на над надо наш не него нее нет ни них но ну о об однако он она они оно
    от очень по под при про с со так также такой там те тем то того тоже той только том тот ту
    ты у уже чем что чтобы эта эти это этот я
    какой какая какие каком каких когда сколько почему зачем где куда откуда чей чья чье
    a an and are as at be but by for from has have in is it of on or that the this to was
    were what when where which who why will with
"""
STOP_WORDS = frozenset(_STOP_WORDS_TEXT.split())


def words(text: str) -> list[str]:
    """Lower-cased word tokens, ё folded to е."""
    return _WORD.findall(text.lower().replace("ё", "е"))


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    stemmer = _RU if _CYRILLIC.search(word) else _EN
    return stemmer.stemWord(word)


def stems(text: str, *, drop_stop_words: bool = True) -> list[str]:
    return [
        stem(w)
        for w in words(text)
        if not (drop_stop_words and w in STOP_WORDS) and not (len(w) == 1 and not w.isdigit())
    ]


def fts_document(text: str) -> str:
    """What goes into the FTS5 column for a chunk."""
    return " ".join(stems(text))


MAX_QUERY_TERMS = 32


def fts_query(text: str) -> str | None:
    """Build a safe FTS5 MATCH expression: quoted stems joined with OR.

    Every term is wrapped in double quotes, so FTS5 syntax typed by a user ("NEAR(",
    "AND", "*", ":", column filters) is searched as plain text and can never change the
    query or raise a syntax error. Returns None when nothing searchable is left.
    """
    unique: list[str] = []
    for s in stems(text):
        if s not in unique:
            unique.append(s)
    if not unique:
        return None
    return " OR ".join('"' + s.replace('"', '""') + '"' for s in unique[:MAX_QUERY_TERMS])
