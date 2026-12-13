"""Project glossary: canonical spellings of terms and the ways STT gets them wrong.

Used in two places:
* ``prompt()`` builds a short hint for engines that accept one (Whisper ``initial_prompt``);
* ``apply()`` deterministically rewrites known misspellings, e.g. "кубернетис" -> "Kubernetes".
  It needs no LLM, cannot change the meaning of a sentence, and is fully testable.

File format (TOML)::

    [[term]]
    canonical = "Kubernetes"
    variants = ["кубернетис", "кубернетес"]
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

# Whisper keeps at most ~224 prompt tokens. Russian text costs roughly one token per
# 2-3 characters, so 400 characters stays safely inside that window.
PROMPT_MAX_CHARS = 400


@dataclass(frozen=True)
class Term:
    canonical: str
    variants: tuple[str, ...] = ()


class Glossary:
    def __init__(self, terms: list[Term]):
        self.terms = terms
        self._rules: list[tuple[re.Pattern[str], str]] = []
        # Longest variants first, so "кубер нетис" wins over "кубер".
        pairs = [(v, t.canonical) for t in terms for v in t.variants if v.strip()]
        for variant, canonical in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
            words = [re.escape(w) for w in variant.split()]
            # (?<!\w) / (?!\w) instead of \b: they also work for terms ending in "+" or "#".
            pattern = re.compile(r"(?<!\w)" + r"[\s\-]+".join(words) + r"(?!\w)", re.IGNORECASE)
            self._rules.append((pattern, canonical))

    @classmethod
    def load(cls, path: Path | str) -> Glossary:
        with Path(path).open("rb") as fh:
            data = tomllib.load(fh)
        terms = []
        for i, raw in enumerate(data.get("term", [])):
            canonical = str(raw.get("canonical", "")).strip()
            if not canonical:
                raise ValueError(f"{path}: term #{i + 1} has no 'canonical'")
            variants = tuple(str(v).strip() for v in raw.get("variants", []))
            terms.append(Term(canonical, variants))
        return cls(terms)

    @classmethod
    def empty(cls) -> Glossary:
        return cls([])

    def __len__(self) -> int:
        return len(self.terms)

    def apply(self, text: str) -> str:
        for pattern, canonical in self._rules:
            text = pattern.sub(canonical, text)
        return text

    def prompt(self, max_chars: int = PROMPT_MAX_CHARS) -> str | None:
        """A comma-separated term list that fits the budget, or None for an empty glossary."""
        if not self.terms:
            return None
        head = "Термины: "
        parts: list[str] = []
        for term in self.terms:
            candidate = head + ", ".join([*parts, term.canonical]) + "."
            if len(candidate) > max_chars:
                break
            parts.append(term.canonical)
        return head + ", ".join(parts) + "." if parts else None
