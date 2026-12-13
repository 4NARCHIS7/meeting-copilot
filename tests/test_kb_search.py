from pathlib import Path

import pytest

from meeting_copilot.db import open_db
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.search import SearchHit, VectorIndex, search
from meeting_copilot.kb.store import import_transcript, ingest_document

CORPUS = Path(__file__).parents[1] / "bench" / "kb"
MB = 2**20


@pytest.fixture(scope="module")
def kb():
    conn = open_db(":memory:")
    embedder = FakeEmbedder()
    import_transcript(
        conn, embedder, CORPUS / "meetings" / "2026-11-10_mobile_planning.md", max_bytes=MB
    )
    for name in ("architecture.md", "release_checklist.md", "sla_policy.pdf"):
        ingest_document(conn, embedder, CORPUS / "docs" / name, max_bytes=MB)
    return conn, embedder


def test_exact_identifier_is_found_by_full_text(kb):
    conn, embedder = kb
    hit = search(conn, embedder, "INC-4821", k=1)[0]
    assert "INC-4821" in hit.text
    assert hit.fts_rank == 1


@pytest.mark.parametrize("mode", ["hybrid", "fts", "vector"])
def test_every_mode_returns_k_sorted_hits(kb, mode):
    conn, embedder = kb
    hits = search(conn, embedder, "откат релиза helm rollback", k=3, mode=mode)
    assert 1 <= len(hits) <= 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_hybrid_records_both_ranks(kb):
    conn, embedder = kb
    top = search(conn, embedder, "helm rollback откат", k=1)[0]
    assert top.section and top.section.endswith("Откат")
    assert top.fts_rank and top.vector_rank


@pytest.mark.parametrize(
    "query",
    [
        'релиз" OR NEAR(* "дата) AND col:*',
        "'; DROP TABLE chunks; --",
        "\x00\x1b[31m",
        "*",
        "a" * 10_000,
    ],
)
def test_hostile_queries_do_not_break_search(kb, query):
    conn, embedder = kb
    search(conn, embedder, query)  # must not raise
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0


def test_empty_query_returns_nothing(kb):
    conn, embedder = kb
    assert search(conn, embedder, "   ") == []


def test_vector_index_reloads_after_new_chunks(tmp_path):
    conn = open_db(":memory:")
    embedder = FakeEmbedder()
    index = VectorIndex()
    assert search(conn, embedder, "дежурства", index=index) == []
    doc = tmp_path / "duty.txt"
    doc.write_text("Регламент дежурств и алертов", encoding="utf-8")
    ingest_document(conn, embedder, doc, max_bytes=MB)
    assert search(conn, embedder, "дежурства", index=index, mode="vector")


def _hit(**overrides) -> SearchHit:
    base = {
        "chunk_id": 1,
        "score": 1.0,
        "text": "t",
        "kind": "meeting",
        "source_id": 1,
        "source_title": "Планёрка",
        "source_date": "2026-11-10T00:00:00",
        "t_start": 75.0,
        "t_end": 152.0,
        "page": None,
        "section": None,
        "fts_rank": 1,
        "vector_rank": 1,
        "vector_score": 0.9,
    }
    return SearchHit(**{**base, **overrides})


def test_citations():
    assert _hit().citation == "Планёрка (2026-11-10), 01:15–02:32"
    assert _hit(source_date=None, t_end=None).citation == "Планёрка, 01:15"
    doc = {"kind": "document", "source_date": None, "t_start": None, "t_end": None}
    assert _hit(**doc, source_title="sla.pdf", page=2).citation == "sla.pdf, стр. 2"
    assert (
        _hit(**doc, source_title="a.md", section="Деплой › Откат").citation
        == "a.md › Деплой › Откат"
    )
    assert _hit(**doc, source_title="notes.txt").citation == "notes.txt"


def test_a_stale_index_snapshot_never_returns_another_workspaces_chunk(tmp_path):
    """Audit F01: vectors are searched in a snapshot. Between the snapshot and reading the
    chunk text the id may have been deleted and given to another visitor's document."""
    conn = open_db(":memory:")
    embedder = FakeEmbedder()
    index = VectorIndex()
    mine, other = "a" * 32, "b" * 32
    doc = tmp_path / "duty.txt"
    doc.write_text("Регламент дежурств и алертов", encoding="utf-8")
    ingest_document(conn, embedder, doc, max_bytes=MB, workspace=mine)
    assert search(conn, embedder, "дежурства", index=index, workspaces=(mine,))
    # The same chunk id now belongs to the other workspace, while the snapshot still says
    # "mine" (an UPDATE does not move the index version, as a reused id would not either).
    with conn:
        conn.execute("UPDATE chunks SET workspace = ?, text = 'чужой секрет'", (other,))
        conn.execute("UPDATE documents SET workspace = ?", (other,))
    for mode in ("hybrid", "vector", "fts"):
        hits = search(conn, embedder, "дежурства", index=index, workspaces=(mine,), mode=mode)
        assert not [h for h in hits if "чужой" in h.text], mode
