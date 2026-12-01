from pathlib import Path

import pytest

from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.eval import load_questions, run_eval, save_report

CORPUS = Path(__file__).parents[1] / "bench" / "kb"


def test_question_set_is_well_formed():
    questions = load_questions(CORPUS / "questions.toml")
    assert len(questions) == 20
    assert len({q.id for q in questions}) == 20
    types = [q.type for q in questions]
    assert types.count("unanswerable") >= 3 and types.count("injection") >= 3


def test_bad_question_is_rejected(tmp_path):
    path = tmp_path / "q.toml"
    path.write_text('[[question]]\nid="x"\ntype="answerable"\ntext="?"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="source and needle"):
        load_questions(path)


def test_eval_runs_end_to_end_offline(tmp_path):
    # The fake embedder only knows shared word stems, so only the pipeline and the
    # full-text side are meaningful here; real numbers come from `mc kb-eval` with e5.
    report = run_eval(CORPUS, FakeEmbedder())
    assert report.corpus["meetings"] >= 5 and report.corpus["documents"] >= 5
    by_id = {q.id: q for q in report.questions}
    assert by_id["q03"].rank["fts"] == 1  # an exact incident id is the full-text case
    assert all(by_id[i].rank["hybrid"] is None for i in ("q18", "q19", "q20"))
    assert {m.mode for m in report.metrics} == {"hybrid", "fts", "vector"}
    md_path, json_path = save_report(report, tmp_path)
    assert "| q01 |" in md_path.read_text(encoding="utf-8") and json_path.exists()
