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

import json
import re
import sqlite3
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Whisper keeps at most ~224 prompt tokens. Russian text costs roughly one token per
# 2-3 characters, so 400 characters stays safely inside that window.
PROMPT_MAX_CHARS = 400

_CASE_SUFFIXES = r"(?:ами|ями|ом|ем|ой|ей|ов|ев|ах|ях|ам|ям|а|я|о|е|у|ю|ы|и|s|es)"
_VOWEL_ENDINGS = frozenset("аяоеыиу")


class GlossaryError(ValueError):
    pass


class GlossaryValidationError(GlossaryError):
    pass


class GlossaryConflictError(GlossaryError):
    pass


class GlossaryNotFoundError(GlossaryError):
    pass


@dataclass(frozen=True)
class Term:
    canonical: str
    variants: tuple[str, ...] = ()


def _parse_toml_terms(path: Path | str) -> list[Term]:
    with Path(path).open("rb") as fh:
        data = tomllib.load(fh)
    terms: list[Term] = []
    for i, raw in enumerate(data.get("term", [])):
        canonical = str(raw.get("canonical", "")).strip()
        if not canonical:
            raise ValueError(f"{path}: term #{i + 1} has no 'canonical'")
        variants = tuple(str(v).strip() for v in raw.get("variants", []) if str(v).strip())
        terms.append(Term(canonical, variants))
    return terms


def _is_safe_prefix_variant(variant: str) -> bool:
    return (
        len(variant) >= 6
        and "-" not in variant
        and not any(ch.isspace() for ch in variant)
        and variant.replace("_", "").isalnum()
    )


class Glossary:
    def __init__(self, terms: list[Term]):
        self.terms = terms
        # (is_exact, variant_key_len, pattern_str, canonical)
        raw_rules: list[tuple[bool, int, str, str]] = []
        for term in terms:
            for raw_variant in term.variants:
                variant = raw_variant.strip()
                if not variant:
                    continue
                words = [re.escape(w) for w in variant.split()]
                # (?<!\w) / (?!\w) instead of \b: they also work for terms ending in "+" or "#".
                exact_pat = r"(?<!\w)" + r"[\s\-]+".join(words) + r"(?!\w)"
                raw_rules.append((True, len(variant), exact_pat, term.canonical))

                if _is_safe_prefix_variant(variant):
                    bases = [variant]
                    if len(variant) >= 7 and variant[-1].lower() in _VOWEL_ENDINGS:
                        bases.append(variant[:-1])
                    for base in bases:
                        prefix_pat = (
                            r"(?<!\w)" + re.escape(base) + r"(?:" + _CASE_SUFFIXES + r")?(?!\w)"
                        )
                        raw_rules.append((False, len(base), prefix_pat, term.canonical))

        raw_rules.sort(key=lambda rule: (rule[0], rule[1]), reverse=True)
        seen_patterns: set[str] = set()
        deduped: list[tuple[str, str]] = []
        for _, _, pat, canonical in raw_rules:
            key = pat.lower()
            if key in seen_patterns:
                continue
            seen_patterns.add(key)
            deduped.append((pat, canonical))

        self._canonicals: tuple[str, ...] = tuple(canonical for _, canonical in deduped)
        self._pattern: re.Pattern[str] | None = (
            re.compile("|".join(f"({pat})" for pat, _ in deduped), re.IGNORECASE)
            if deduped
            else None
        )

    @classmethod
    def load(cls, path: Path | str) -> Glossary:
        return cls(_parse_toml_terms(path))

    @classmethod
    def empty(cls) -> Glossary:
        return cls([])

    def __len__(self) -> int:
        return len(self.terms)

    def apply(self, text: str) -> str:
        if self._pattern is None or not text:
            return text
        canonicals = self._canonicals
        return self._pattern.sub(
            lambda m: canonicals[m.lastindex - 1] if m.lastindex is not None else m.group(0),
            text,
        )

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


# ----------------------------------------------------------------------- SQLite CRUD


def _term_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "canonical": str(row["canonical"]),
        "variants": [str(v) for v in json.loads(row["variants"])],
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _clean_variants(variants: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in variants:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out


def _mark_seeded(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO kb_meta (key, value) VALUES ('glossary_seeded', '1')"
        " ON CONFLICT (key) DO UPDATE SET value = '1'"
    )


def _check_conflicts(
    conn: sqlite3.Connection,
    canonical: str,
    variants: list[str],
    *,
    exclude_id: int | None,
) -> None:
    rows = conn.execute("SELECT id, canonical, variants FROM glossary_terms").fetchall()
    canonical_lower = canonical.lower()
    variant_lowers = {v.lower() for v in variants}
    for r in rows:
        rid = int(r["id"])
        if exclude_id is not None and rid == exclude_id:
            continue
        other_canonical = str(r["canonical"])
        other_canonical_lower = other_canonical.lower()
        if other_canonical_lower == canonical_lower:
            raise GlossaryConflictError(f"term {canonical!r} already exists")
        if other_canonical_lower in variant_lowers:
            raise GlossaryConflictError(
                f"variant matches another term's canonical spelling: {other_canonical!r}"
            )
        other_variants = {str(v).lower() for v in json.loads(r["variants"])}
        if canonical_lower in other_variants:
            raise GlossaryConflictError(
                f"canonical {canonical!r} matches a variant of {other_canonical!r}"
            )


def list_terms(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT id, canonical, variants, created_at, updated_at FROM glossary_terms ORDER BY id"
    ).fetchall()
    return [_term_dict(r) for r in rows]


def upsert_term(
    conn: sqlite3.Connection,
    canonical: str,
    variants: Sequence[str],
    term_id: int | None = None,
) -> dict[str, Any]:
    clean_canonical = str(canonical).strip()
    if not clean_canonical:
        raise GlossaryValidationError("canonical must not be empty")
    clean_variants = _clean_variants(variants)

    exclude_id = term_id
    if exclude_id is None:
        existing = conn.execute(
            "SELECT id FROM glossary_terms WHERE canonical = ? COLLATE NOCASE",
            (clean_canonical,),
        ).fetchone()
        if existing is not None:
            exclude_id = int(existing["id"])
    _check_conflicts(conn, clean_canonical, clean_variants, exclude_id=exclude_id)

    encoded_variants = json.dumps(clean_variants, ensure_ascii=False)
    with conn:
        if term_id is not None:
            cur = conn.execute(
                "UPDATE glossary_terms SET canonical = ?, variants = ?,"
                " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?",
                (clean_canonical, encoded_variants, term_id),
            )
            if cur.rowcount == 0:
                raise GlossaryNotFoundError(f"glossary term #{term_id} not found")
            target_id = term_id
        else:
            conn.execute(
                "INSERT INTO glossary_terms (canonical, variants) VALUES (?, ?)"
                " ON CONFLICT (canonical) DO UPDATE SET"
                " canonical = excluded.canonical,"
                " variants = excluded.variants,"
                " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
                (clean_canonical, encoded_variants),
            )
            row = conn.execute(
                "SELECT id FROM glossary_terms WHERE canonical = ? COLLATE NOCASE",
                (clean_canonical,),
            ).fetchone()
            if row is None:  # pragma: no cover - just inserted/updated above
                raise GlossaryNotFoundError(f"glossary term {clean_canonical!r} not found")
            target_id = int(row["id"])
        _mark_seeded(conn)
    saved = conn.execute(
        "SELECT id, canonical, variants, created_at, updated_at FROM glossary_terms WHERE id = ?",
        (target_id,),
    ).fetchone()
    if saved is None:  # pragma: no cover - just inserted/updated above
        raise GlossaryNotFoundError(f"glossary term #{target_id} not found")
    return _term_dict(saved)


def delete_term(conn: sqlite3.Connection, term_id: int) -> bool:
    with conn:
        cur = conn.execute("DELETE FROM glossary_terms WHERE id = ?", (term_id,))
        _mark_seeded(conn)
    return cur.rowcount > 0


def seed_from_toml(
    conn: sqlite3.Connection,
    path: Path | str,
    *,
    overwrite: bool = False,
) -> int:
    terms = _parse_toml_terms(path)
    with conn:
        for term in terms:
            cleaned = _clean_variants(term.variants)
            encoded = json.dumps(cleaned, ensure_ascii=False)
            if overwrite:
                conn.execute(
                    "INSERT INTO glossary_terms (canonical, variants) VALUES (?, ?)"
                    " ON CONFLICT (canonical) DO UPDATE SET"
                    " canonical = excluded.canonical,"
                    " variants = excluded.variants,"
                    " updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
                    (term.canonical, encoded),
                )
            else:
                conn.execute(
                    "INSERT INTO glossary_terms (canonical, variants) VALUES (?, ?)"
                    " ON CONFLICT (canonical) DO NOTHING",
                    (term.canonical, encoded),
                )
        _mark_seeded(conn)
    return len(terms)


def ensure_seeded(conn: sqlite3.Connection, toml_path: Path | None) -> None:
    if toml_path is None:
        return
    try:
        has_rows = conn.execute("SELECT 1 FROM glossary_terms LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        return
    seeded = conn.execute("SELECT value FROM kb_meta WHERE key = 'glossary_seeded'").fetchone()
    if not has_rows and not (seeded and seeded[0] == "1") and Path(toml_path).exists():
        seed_from_toml(conn, toml_path, overwrite=False)


def effective_terms(conn: sqlite3.Connection, toml_path: Path | None) -> list[Term]:
    """The terms in use: the database's, or the TOML file's until the database has its own."""
    try:
        rows = conn.execute("SELECT canonical, variants FROM glossary_terms ORDER BY id").fetchall()
    except sqlite3.OperationalError:
        rows = []
    if rows:
        return [
            Term(str(r["canonical"]), tuple(str(v) for v in json.loads(r["variants"])))
            for r in rows
        ]
    seeded = conn.execute("SELECT value FROM kb_meta WHERE key = 'glossary_seeded'").fetchone()
    if seeded and seeded[0] == "1":
        return []
    return _parse_toml_terms(toml_path) if toml_path and Path(toml_path).exists() else []


def load_effective_glossary(conn: sqlite3.Connection, toml_path: Path | None) -> Glossary:
    return Glossary(effective_terms(conn, toml_path))
