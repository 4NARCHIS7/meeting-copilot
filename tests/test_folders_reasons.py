"""Connected folders keep why a file or the folder failed as note codes (migration 0009),
and the web UI gets them in Russian."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient
from folder_kit import FakeOcrExtractor, pdf_bytes, settle

from meeting_copilot import notes
from meeting_copilot.api import create_app
from meeting_copilot.bench.office import Slide, pptx_bytes
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.extract import Extracted, ExtractError, Limits, Part
from meeting_copilot.folders import add_folder, get_folder, problem_files
from meeting_copilot.folders.sync import MAX_ATTEMPTS, SyncOptions, sync_folder
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.notes import Note
from meeting_copilot.rag.providers.fake import FakeLLM

BASE = "http://127.0.0.1:8765"


def _codes_by_path(conn, folder_id: int) -> dict[str, list[str]]:
    return {p["rel_path"]: [n.code for n in p["notes"]] for p in problem_files(conn, folder_id)}


def _file(conn, rel_path: str = "scan.pdf"):
    row = conn.execute(
        "SELECT status, reason_codes, attempts FROM folder_files WHERE rel_path = ?", (rel_path,)
    ).fetchone()
    return row["status"], [n.code for n in notes.load(row["reason_codes"])], row["attempts"]


def test_folder_sync_reason_codes_and_api_surface(isolated_env: Path):
    settings = load_settings(data_dir=isolated_env / "data", llm_provider="fake")
    conn = open_db(settings.db_path)
    root = isolated_env / "docs"
    root.mkdir()

    # 1. too_large (size > max_bytes)
    (root / "huge.txt").write_text("x" * 25_000, encoding="utf-8")
    # 2. no_text (empty text file)
    (root / "empty.md").write_text("   \n", encoding="utf-8")
    # 3. symlink
    outside = isolated_env / "outside.txt"
    outside.write_text("external", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)
    # 4. hidden_content (hidden slide in pptx)
    (root / "deck.pptx").write_bytes(
        pptx_bytes(
            [
                Slide("Public", ["Visible text"]),
                Slide("Secret", ["Hidden text"], hidden=True),
            ]
        )
    )
    # 5. scanned PDF for no_ocr / ocr_disabled / ocr_pending
    (root / "scan.pdf").write_bytes(pdf_bytes([None, None]))

    for p in root.rglob("*"):
        settle(p)
    settle(root)

    folder = add_folder(conn, root, data_dir=settings.data_dir)
    embedder = FakeEmbedder()

    # Pass A: OCR disabled -> ocr_disabled
    with FakeOcrExtractor(limits=Limits(max_bytes=20_000)) as ext_no_ocr:
        ext_no_ocr.available = False
        sync_folder(conn, embedder, folder.id, ext_no_ocr, SyncOptions(ocr=False))
        codes = _codes_by_path(conn, folder.id)
        assert codes["huge.txt"] == ["larger_than_mb"]
        assert codes["empty.md"] == ["no_text"]
        assert codes["link.txt"] == ["symlink"]
        assert codes["deck.pptx"] == ["hidden_slides"]
        assert codes["scan.pdf"] == ["ocr_off"]

    # Pass B: OCR enabled in options, but ocr_available() is False -> no_ocr
    with FakeOcrExtractor(limits=Limits(max_bytes=20_000)) as ext_missing:
        ext_missing.available = False
        sync_folder(conn, embedder, folder.id, ext_missing, SyncOptions(ocr=True))
        assert _codes_by_path(conn, folder.id)["scan.pdf"] == ["ocr_unavailable"]

    # Pass C: the web UI gets the reasons in Russian
    client = TestClient(create_app(settings, embedder=embedder, llm=FakeLLM()), base_url=BASE)
    api_resp = client.get(f"/api/folders/{folder.id}").json()
    by_rel = {p["rel_path"]: p["reason"] for p in api_resp["problems"]}
    assert by_rel["huge.txt"].startswith("файл больше ")  # the limit, in MB
    assert by_rel["deck.pptx"] == "скрытые слайды не прочитаны: 1"
    assert by_rel["scan.pdf"].startswith("ждёт распознавания текста: нужен macOS")
    conn.close()


def test_ocr_pending_takes_precedence_over_hidden_content(isolated_env: Path):
    conn = open_db(isolated_env / "data" / "db.sqlite3")
    root = isolated_env / "mix"
    root.mkdir()
    (root / "mixed.pdf").write_bytes(pdf_bytes(["Typed page", ""]))
    settle(root / "mixed.pdf")
    folder = add_folder(conn, root, data_dir=isolated_env / "data")

    class _MixedExtractor(FakeOcrExtractor):
        def extract(self, fd: int, kind: str) -> Extracted:
            return Extracted(
                kind=kind,
                pages=2,
                parts=[Part(text="Typed page", page=1)],
                ocr_pages=[2],
                notes=[Note("hidden_slides", 1)],
            )

        def recognize(self, fd: int, kind: str, page: int) -> str:
            raise ExtractError("timeout", "slow")

    with _MixedExtractor() as ext:
        # First pass fails recognition transiently (attempt 1 < MAX_ATTEMPTS -> timeout, status=ocr)
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        status, codes, attempts = _file(conn, "mixed.pdf")
        assert (status, attempts) == ("ocr", 1)
        assert codes == ["ocr_failed", "timeout", "retry"]
    conn.close()


def test_transient_ocr_failures_and_ocr_failed_terminal_code(isolated_env: Path):
    conn = open_db(isolated_env / "data" / "db.sqlite3")
    root = isolated_env / "scans"
    root.mkdir()
    (root / "scan.pdf").write_bytes(pdf_bytes([None]))
    settle(root / "scan.pdf")
    folder = add_folder(conn, root, data_dir=isolated_env / "data")

    class _FlakyOcr(FakeOcrExtractor):
        code = "crashed"

        def recognize(self, fd: int, kind: str, page: int) -> str:
            raise ExtractError(self.code, f"worker {self.code}")

    with _FlakyOcr() as ext:
        # Attempts 1 and 2 stay in status 'ocr' and say why ('crashed' / 'timeout')
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        status, codes, attempts = _file(conn)
        assert (status, codes, attempts) == ("ocr", ["ocr_failed", "crashed", "retry"], 1)

        ext.code = "timeout"
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        status, codes, attempts = _file(conn)
        assert (status, codes, attempts) == ("ocr", ["ocr_failed", "timeout", "retry"], 2)

        # Attempt MAX_ATTEMPTS (3) transitions to terminal status='failed', the note says it gave up
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        status, codes, attempts = _file(conn)
        assert (status, attempts) == ("failed", MAX_ATTEMPTS)
        assert codes == ["ocr_failed", "timeout", "gave_up"]
    conn.close()


def test_folder_error_codes_file_limit_and_unavailable(isolated_env: Path):
    conn = open_db(isolated_env / "data" / "db.sqlite3")
    root = isolated_env / "limited"
    root.mkdir()
    for i in range(4):
        p = root / f"f{i}.txt"
        p.write_text(f"doc {i}", encoding="utf-8")
        settle(p)
    folder = add_folder(conn, root, data_dir=isolated_env / "data")

    with FakeOcrExtractor() as ext:
        report_limit = sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(max_files=2))
        assert not report_limit.complete
        assert [n.code for n in get_folder(conn, folder.id).error_notes] == ["too_many_files"]

        # Delete folder directory -> folder_unavailable
        shutil.rmtree(root)
        report_gone = sync_folder(conn, FakeEmbedder(), folder.id, ext, replace(SyncOptions()))
        assert report_gone.error is not None
        assert [n.code for n in get_folder(conn, folder.id).error_notes] == ["folder_unavailable"]
    conn.close()
