"""Transcript quality metrics: word error rate and accuracy of glossary terms."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from meeting_copilot.glossary import Glossary

_NON_WORD = re.compile(r"[^\w\s]+")


def normalize(text: str) -> list[str]:
    """Lower-case, ё -> е, punctuation dropped. Applied to reference and hypothesis alike,
    so WER counts wrong words, not differences in commas or capital letters."""
    text = text.lower().replace("ё", "е").replace("_", " ")
    return _NON_WORD.sub(" ", text).split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("Reference text is empty")
    return edit_distance(ref, hyp) / len(ref)


@dataclass(frozen=True)
class TermScore:
    hits: int
    total: int
    missed: dict[str, int] = field(default_factory=dict)  # canonical -> times missed

    @property
    def accuracy(self) -> float:
        return self.hits / self.total if self.total else 1.0


def _count(term: str, text: str) -> int:
    words = [re.escape(w) for w in term.split()]
    pattern = r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)"
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def term_accuracy(reference: str, hypothesis: str, glossary: Glossary) -> TermScore:
    """How many glossary terms in the reference appear spelled canonically in the hypothesis.

    Strict on purpose: "Кубернетис" does not count as "Kubernetes", because search and
    summaries need the canonical spelling. Counts are matched per term, not per position.
    """
    hits = total = 0
    missed: dict[str, int] = {}
    for term in glossary.terms:
        in_ref = _count(term.canonical, reference)
        if not in_ref:
            continue
        found = min(in_ref, _count(term.canonical, hypothesis))
        hits += found
        total += in_ref
        if found < in_ref:
            missed[term.canonical] = in_ref - found
    return TermScore(hits, total, missed)
