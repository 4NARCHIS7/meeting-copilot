import pytest

from meeting_copilot.bench.metrics import edit_distance, normalize, term_accuracy, wer
from meeting_copilot.glossary import Glossary, Term


def test_normalize_ignores_case_punctuation_and_yo():
    assert normalize("Ещё раз: CI/CD, Kubernetes!") == ["еще", "раз", "ci", "cd", "kubernetes"]


def test_edit_distance():
    assert edit_distance(["a", "b", "c"], ["a", "x", "c", "d"]) == 2  # 1 sub + 1 ins
    assert edit_distance([], ["a"]) == 1


def test_wer_values():
    assert wer("закрыть тикет в Jira", "Закрыть тикет в Jira.") == 0.0
    assert wer("закрыть тикет в Jira", "закрыть тикет в джира") == pytest.approx(0.25)


def test_wer_needs_a_reference():
    with pytest.raises(ValueError, match="Reference text is empty"):
        wer("", "что-то")


def test_term_accuracy_is_strict_about_spelling():
    g = Glossary([Term("Kubernetes", ("кубернетис",)), Term("Jira"), Term("Redis")])
    ref = "Kubernetes и Kubernetes, задачи в Jira"
    score = term_accuracy(ref, "кубернетис и Kubernetes, задачи в jira", g)
    assert (score.hits, score.total) == (2, 3)
    assert score.missed == {"Kubernetes": 1}
    assert score.accuracy == pytest.approx(2 / 3)


def test_term_accuracy_without_terms_in_reference_is_perfect():
    score = term_accuracy("просто текст", "просто текст", Glossary([Term("Kafka")]))
    assert score.total == 0 and score.accuracy == 1.0
