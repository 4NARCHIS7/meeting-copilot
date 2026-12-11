from pathlib import Path

import pytest

from meeting_copilot.audio import Channel
from meeting_copilot.db import open_db
from meeting_copilot.glossary import Glossary, Term
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.search import search
from meeting_copilot.kb.store import (
    DocumentError,
    EmbeddingMismatchError,
    KnowledgeBaseError,
    import_transcript,
    ingest_document,
    reindex_all,
    reindex_meeting,
    stored_embedding_model,
)
from meeting_copilot.transcripts import StoredSegment, save_meeting

CORPUS = Path(__file__).parents[1] / "bench" / "kb"
MB = 2**20


@pytest.fixture
def conn():
    return open_db(":memory:")


@pytest.fixture
def embedder():
    return FakeEmbedder()


def raw_segments(*texts: str) -> list[StoredSegment]:
    return [
        StoredSegment(Channel.ME if i % 2 == 0 else Channel.THEM, i * 10.0, i * 10.0 + 9, t, t)
        for i, t in enumerate(texts)
    ]


def counts(conn) -> tuple[int, int, int]:
    one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return (
        one("SELECT COUNT(*) FROM chunks"),
        one("SELECT COUNT(*) FROM chunks_fts"),
        one("SELECT COUNT(*) FROM chunk_vectors"),
    )


def make_meeting(conn, *texts: str) -> int:
    return save_meeting(
        conn,
        title="Планёрка",
        source_name=None,
        duration_s=60,
        stt_engine="fake",
        language="ru",
        segments=raw_segments(*texts),
        started_at="2026-11-10",
    )


# ------------------------------------------------------------------ reindex_meeting


def test_reindex_meeting_is_idempotent(conn, embedder):
    mid = make_meeting(conn, "Релиз переносим на 14 декабря", "Деплоим в кубернетис")
    first = reindex_meeting(conn, embedder, mid)
    snapshot = conn.execute("SELECT ordinal, text, search_text FROM chunks").fetchall()
    second = reindex_meeting(conn, embedder, mid)
    assert first == second >= 1
    assert counts(conn) == (first, first, first)  # no duplicates, no orphans
    assert conn.execute("SELECT ordinal, text, search_text FROM chunks").fetchall() == snapshot


def test_reindex_with_updated_glossary_rewrites_text_from_raw(conn, embedder):
    mid = make_meeting(conn, "Деплоим в кубернетис сегодня", "Ок")
    reindex_meeting(conn, embedder, mid)
    assert not search(conn, embedder, "Kubernetes", mode="fts")

    glossary = Glossary([Term("Kubernetes", ("кубернетис",))])
    reindex_meeting(conn, embedder, mid, glossary=glossary)

    text, raw = conn.execute(
        "SELECT text, text_raw FROM segments WHERE meeting_id = ? ORDER BY t_start", (mid,)
    ).fetchone()
    assert (text, raw) == ("Деплоим в Kubernetes сегодня", "Деплоим в кубернетис сегодня")
    hits = search(conn, embedder, "Kubernetes", mode="fts")
    assert hits and "Kubernetes" in hits[0].text
    assert counts(conn)[0] == counts(conn)[1] == counts(conn)[2]


def test_reindex_after_retranscription_drops_old_text(conn, embedder):
    mid = make_meeting(conn, "старая фраза про бюджет")
    reindex_meeting(conn, embedder, mid)
    with conn:  # what a re-transcription does: replace the segments
        conn.execute("DELETE FROM segments WHERE meeting_id = ?", (mid,))
        conn.execute(
            "INSERT INTO segments (meeting_id, channel, t_start, t_end, text, text_raw)"
            " VALUES (?, 'me', 0, 5, 'новая фраза про сроки', 'новая фраза про сроки')",
            (mid,),
        )
    reindex_meeting(conn, embedder, mid)
    assert not search(conn, embedder, "бюджет", mode="fts")
    assert search(conn, embedder, "сроки", mode="fts")


def test_reindex_unknown_meeting(conn, embedder):
    with pytest.raises(KnowledgeBaseError, match="#999"):
        reindex_meeting(conn, embedder, 999)


def test_deleting_a_meeting_removes_its_index(conn, embedder):
    mid = make_meeting(conn, "что-то важное")
    reindex_meeting(conn, embedder, mid)
    with conn:
        conn.execute("DELETE FROM meetings WHERE id = ?", (mid,))
    assert counts(conn) == (0, 0, 0)


def test_index_version_moves_on_every_change(conn, embedder):
    def version() -> int:
        sql = "SELECT value FROM kb_meta WHERE key = 'index_version'"
        return int(conn.execute(sql).fetchone()[0])

    before = version()
    reindex_meeting(conn, embedder, make_meeting(conn, "раз"))
    assert version() > before


# ----------------------------------------------------------------- embedding model


def test_vectors_of_different_models_are_never_mixed(conn, embedder):
    reindex_meeting(conn, embedder, make_meeting(conn, "релиз"))
    other = FakeEmbedder(dim=64)
    with pytest.raises(EmbeddingMismatchError, match="mc reindex --all"):
        reindex_meeting(conn, other, make_meeting(conn, "ещё"))
    with pytest.raises(EmbeddingMismatchError):
        search(conn, other, "релиз")


def test_reindex_all_switches_model(conn, embedder):
    reindex_meeting(conn, embedder, make_meeting(conn, "релиз в декабре"))
    ingest_document(conn, embedder, CORPUS / "docs" / "onboarding.txt", max_bytes=MB)
    other = FakeEmbedder(dim=64)
    meetings, documents = reindex_all(conn, other)
    assert (meetings, documents) == (1, 1)
    assert stored_embedding_model(conn) == (other.name, 64)
    assert search(conn, other, "релиз")
    sizes = {len(r[0]) for r in conn.execute("SELECT vector FROM chunk_vectors")}
    assert sizes == {64 * 4}


# ------------------------------------------------------------------------ documents


@pytest.mark.parametrize(
    ("name", "kind"),
    [("architecture.md", "md"), ("onboarding.txt", "txt"), ("sla_policy.pdf", "pdf")],
)
def test_ingest_each_document_type(conn, embedder, name, kind):
    result = ingest_document(conn, embedder, CORPUS / "docs" / name, max_bytes=MB)
    assert result.created and result.chunks >= 1
    row = conn.execute("SELECT name, kind FROM documents").fetchone()
    assert tuple(row) == (name, kind)
    assert counts(conn) == (result.chunks,) * 3


def test_pdf_chunks_know_their_page(conn, embedder):
    ingest_document(conn, embedder, CORPUS / "docs" / "sla_policy.pdf", max_bytes=MB)
    hits = search(conn, embedder, "P1 время реакции", mode="fts")
    assert hits[0].page == 2 and hits[0].citation == "sla_policy.pdf, стр. 2"


def test_same_file_twice_is_stored_once(conn, embedder, tmp_path):
    copy = tmp_path / "renamed.md"
    copy.write_bytes((CORPUS / "docs" / "architecture.md").read_bytes())
    first = ingest_document(conn, embedder, CORPUS / "docs" / "architecture.md", max_bytes=MB)
    second = ingest_document(conn, embedder, copy, max_bytes=MB)
    assert not second.created and second.document_id == first.document_id
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1


def test_document_limits_and_types(conn, embedder, tmp_path):
    big = tmp_path / "big.txt"
    big.write_text("слово " * 1000, encoding="utf-8")
    with pytest.raises(DocumentError, match="limit"):
        ingest_document(conn, embedder, big, max_bytes=1000)

    exe = tmp_path / "tool.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(DocumentError, match="unsupported"):
        ingest_document(conn, embedder, exe, max_bytes=MB)

    binary = tmp_path / "fake.txt"
    binary.write_bytes(b"text\x00\x01\x02")
    with pytest.raises(DocumentError, match="binary"):
        ingest_document(conn, embedder, binary, max_bytes=MB)

    empty = tmp_path / "empty.md"
    empty.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(DocumentError, match="no text"):
        ingest_document(conn, embedder, empty, max_bytes=MB)
    assert counts(conn) == (0, 0, 0)


def test_cp1251_text_is_decoded(conn, embedder, tmp_path):
    old = tmp_path / "old.txt"
    old.write_bytes("Регламент дежурств".encode("cp1251"))
    ingest_document(conn, embedder, old, max_bytes=MB)
    assert search(conn, embedder, "дежурства", mode="fts")[0].text == "Регламент дежурств"


def test_broken_and_encrypted_pdfs_are_rejected(conn, embedder, tmp_path):
    from pypdf import PdfReader, PdfWriter

    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7\n this is not really a pdf")
    with pytest.raises(DocumentError, match="cannot read PDF"):
        ingest_document(conn, embedder, broken, max_bytes=MB)

    writer = PdfWriter()
    for page in PdfReader(CORPUS / "docs" / "sla_policy.pdf").pages:
        writer.add_page(page)
    writer.encrypt("secret")
    locked = tmp_path / "locked.pdf"
    with open(locked, "wb") as fh:
        writer.write(fh)
    with pytest.raises(DocumentError, match="encrypted"):
        ingest_document(conn, embedder, locked, max_bytes=MB)


def test_aes_encrypted_pdf_is_a_bad_document(conn, embedder, tmp_path, aes256_pdf):
    """Security audit F11: opening an AES file needs `cryptography`, which is not installed;
    pypdf's DependencyError used to escape as a server error (500 for the upload)."""
    path = tmp_path / "aes.pdf"
    path.write_bytes(aes256_pdf)
    with pytest.raises(DocumentError, match="cannot read PDF"):
        ingest_document(conn, embedder, path, max_bytes=MB)


@pytest.mark.parametrize(
    "error",
    [
        NotImplementedError("unsupported filter"),
        RecursionError("maximum recursion depth exceeded"),
        IndexError("list index out of range"),
        AttributeError("'NullObject' object has no attribute 'get'"),
    ],
)
def test_any_pdf_parser_failure_is_a_bad_document(conn, embedder, tmp_path, monkeypatch, error):
    """Security audit F11: built-in errors a malformed file can lead pypdf into."""
    import pypdf

    def failing_reader(*args, **kwargs):
        raise error

    monkeypatch.setattr(pypdf, "PdfReader", failing_reader)
    path = tmp_path / "odd.pdf"
    path.write_bytes(b"%PDF-1.7\n")
    with pytest.raises(DocumentError, match=type(error).__name__):
        ingest_document(conn, embedder, path, max_bytes=MB)


def test_control_characters_are_stripped_from_names(conn, embedder, tmp_path):
    path = tmp_path / "evil\x1b[31mname.md"
    path.write_text("# Заголовок\n\nтекст", encoding="utf-8")
    result = ingest_document(conn, embedder, path, max_bytes=MB)
    assert result.name == "evil[31mname.md"


# ----------------------------------------------------------------------- transcripts


def test_import_transcript_creates_an_indexed_meeting(conn, embedder):
    path = CORPUS / "meetings" / "2026-11-10_mobile_planning.md"
    meeting_id, chunks = import_transcript(conn, embedder, path, max_bytes=MB)
    title, date, engine = conn.execute(
        "SELECT title, started_at, stt_engine FROM meetings WHERE id = ?", (meeting_id,)
    ).fetchone()
    assert (title, date, engine) == ("Планёрка мобильной команды", "2026-11-10", "import")
    hit = search(conn, embedder, "INC-4821", mode="fts")[0]
    assert hit.kind == "meeting" and hit.citation.startswith(
        "Планёрка мобильной команды (2026-11-10), 00:"
    )
    speakers = {r[0] for r in conn.execute("SELECT DISTINCT speaker FROM segments")}
    assert {"Олег", "Ирина", None} <= speakers
    assert chunks == counts(conn)[0]


def test_an_upload_racing_the_same_content_returns_the_stored_document(tmp_path):
    """Two uploads of one file (or an upload and a folder pass) may both pass the "already
    there?" check while embedding: the second one gets the first one's document."""
    from meeting_copilot.kb.store import ingest_document

    db = tmp_path / "kb.sqlite3"
    conn, other = open_db(db), open_db(db)
    path = tmp_path / "note.md"
    path.write_text("# Заметка\n\nТекст для гонки двух загрузок.\n", encoding="utf-8")

    class RacingEmbedder(FakeEmbedder):
        raced = False

        def embed_passages(self, texts):
            if not RacingEmbedder.raced:
                RacingEmbedder.raced = True
                ingest_document(other, FakeEmbedder(), path, max_bytes=10**6)
            return super().embed_passages(texts)

    result = ingest_document(conn, RacingEmbedder(), path, max_bytes=10**6)
    assert RacingEmbedder.raced and result.created is False
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
    assert result.chunks == conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0
