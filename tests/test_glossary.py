from pathlib import Path

import pytest

from meeting_copilot.glossary import Glossary, Term


def test_variants_are_replaced_case_insensitively(glossary_file):
    g = Glossary.load(glossary_file)
    assert g.apply("Деплоим в Кубернетис и пишем в джиру") == "Деплоим в Kubernetes и пишем в Jira"


def test_multiword_variant_matches_space_or_hyphen(glossary_file):
    g = Glossary.load(glossary_file)
    assert g.apply("открыл пул-реквест") == "открыл pull request"
    assert g.apply("открыл пул  реквест") == "открыл pull request"


def test_variant_inside_another_word_is_untouched():
    g = Glossary([Term("Jira", ("джира",))])
    assert g.apply("суперджира") == "суперджира"


def test_longest_variant_wins():
    g = Glossary([Term("Kubernetes", ("кубер", "кубер нетис"))])
    assert g.apply("кубер нетис") == "Kubernetes"


def test_prompt_lists_terms_within_budget():
    g = Glossary([Term(f"Term{i:03d}") for i in range(200)])
    prompt = g.prompt(max_chars=100)
    assert prompt is not None and len(prompt) <= 100
    assert prompt.startswith("Термины: Term000, Term001")


def test_empty_glossary_has_no_prompt_and_changes_nothing():
    g = Glossary.empty()
    assert g.prompt() is None
    assert g.apply("кубернетис") == "кубернетис"


def test_term_without_canonical_is_rejected(tmp_path):
    path = tmp_path / "g.toml"
    path.write_text('[[term]]\nvariants = ["x"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="canonical"):
        Glossary.load(path)


def test_project_benchmark_glossary_is_valid():
    path = Path(__file__).parents[1] / "bench" / "glossary.toml"
    g = Glossary.load(path)
    assert len(g) >= 30
    canonicals = {t.canonical.lower() for t in g.terms}
    for term in g.terms:
        for variant in term.variants:
            # A variant must never be another term's canonical spelling.
            assert variant.lower() not in canonicals - {term.canonical.lower()}
            # Applying the glossary to a variant must give exactly the canonical spelling.
            assert g.apply(variant) == term.canonical, variant
