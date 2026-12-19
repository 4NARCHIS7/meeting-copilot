"""Black-box acceptance tests for R3: structured folder `reason_code` and `error_code`."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient
from folder_kit import FakeOcrExtractor, pdf_bytes, settle

from meeting_copilot.api import create_app
from meeting_copilot.bench.office import Slide, pptx_bytes
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.extract import Extracted, ExtractError, Limits, Part
from meeting_copilot.folders import (
    FolderErrorCode,
    FolderReasonCode,
    add_folder,
    get_folder,
    problem_files,
)
from meeting_copilot.folders.sync import MAX_ATTEMPTS, SyncOptions, sync_folder
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.rag.providers.fake import FakeLLM

BASE = "http://127.0.0.1:8765"


def _reasons_by_path(conn, folder_id: int) -> dict[str, dict]:
    return {p["rel_path"]: p for p in problem_files(conn, folder_id)}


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
        probs = _reasons_by_path(conn, folder.id)
        assert probs["huge.txt"]["reason_code"] == FolderReasonCode.TOO_LARGE.value
        assert probs["empty.md"]["reason_code"] == FolderReasonCode.NO_TEXT.value
        assert probs["link.txt"]["reason_code"] == FolderReasonCode.SYMLINK.value
        assert probs["deck.pptx"]["reason_code"] == FolderReasonCode.HIDDEN_CONTENT.value
        assert probs["scan.pdf"]["reason_code"] == FolderReasonCode.OCR_DISABLED.value

    # Pass B: OCR enabled in options, but ocr_available() is False -> no_ocr
    with FakeOcrExtractor(limits=Limits(max_bytes=20_000)) as ext_missing:
        ext_missing.available = False
        sync_folder(conn, embedder, folder.id, ext_missing, SyncOptions(ocr=True))
        probs = _reasons_by_path(conn, folder.id)
        assert probs["scan.pdf"]["reason_code"] == FolderReasonCode.NO_OCR.value

    # Pass C: Check API returns structured reason_code on /api/folders/{id}
    client = TestClient(create_app(settings, embedder=embedder, llm=FakeLLM()), base_url=BASE)
    api_resp = client.get(f"/api/folders/{folder.id}").json()
    by_rel = {p["rel_path"]: p for p in api_resp["problems"]}
    assert by_rel["huge.txt"]["reason_code"] == "too_large"
    assert by_rel["scan.pdf"]["reason_code"] == "no_ocr"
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
                notes=["1 hidden slide skipped"],
            )

        def recognize(self, fd: int, kind: str, page: int) -> str:
            raise ExtractError("timeout", "slow")

    with _MixedExtractor() as ext:
        # First pass fails recognition transiently (attempt 1 < MAX_ATTEMPTS -> timeout, status=ocr)
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        row = conn.execute(
            "SELECT status, reason_code, attempts FROM folder_files"
            " WHERE folder_id = ? AND rel_path = 'mixed.pdf'",
            (folder.id,),
        ).fetchone()
        assert row["status"] == "ocr"
        assert row["reason_code"] == FolderReasonCode.TIMEOUT.value
        assert row["attempts"] == 1

        # Also verify direct _status_of precedence before OCR runs:
        # ocr_pending > 0 with notes yields status='ocr' and reason_code='ocr_pending'.
        from meeting_copilot.folders.sync import _status_of
        from meeting_copilot.kb.chunking import Chunk
        from meeting_copilot.kb.reader import ReadResult

        res = ReadResult(
            kind="pdf",
            chunks=[Chunk(0, "p1", "p1")],
            pages=2,
            ocr_total=1,
            ocr_done=0,
            notes=["1 hidden slide skipped"],
        )
        status, _, reason_code = _status_of(res, document_id=1, recognizing=True, ocr_enabled=True)
        assert status == "ocr" and reason_code == FolderReasonCode.OCR_PENDING.value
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
        # Attempts 1 and 2 stay in status 'ocr' with transient reason_code ('crashed' / 'timeout')
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        r1 = conn.execute("SELECT status, reason_code, attempts FROM folder_files").fetchone()
        assert (r1["status"], r1["reason_code"], r1["attempts"]) == ("ocr", "crashed", 1)

        ext.code = "timeout"
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        r2 = conn.execute("SELECT status, reason_code, attempts FROM folder_files").fetchone()
        assert (r2["status"], r2["reason_code"], r2["attempts"]) == ("ocr", "timeout", 2)

        # Attempt MAX_ATTEMPTS (3) transitions to terminal status='failed', reason_code='ocr_failed'
        sync_folder(conn, FakeEmbedder(), folder.id, ext, SyncOptions(ocr=True))
        r3 = conn.execute("SELECT status, reason_code, attempts FROM folder_files").fetchone()
        assert (r3["status"], r3["reason_code"], r3["attempts"]) == (
            "failed",
            FolderReasonCode.OCR_FAILED.value,
            MAX_ATTEMPTS,
        )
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
        assert get_folder(conn, folder.id).error_code == FolderErrorCode.FILE_LIMIT_REACHED.value

        # Delete folder directory -> folder_unavailable
        shutil.rmtree(root)
        report_gone = sync_folder(conn, FakeEmbedder(), folder.id, ext, replace(SyncOptions()))
        assert report_gone.error_code == FolderErrorCode.FOLDER_UNAVAILABLE.value
        assert get_folder(conn, folder.id).error_code == FolderErrorCode.FOLDER_UNAVAILABLE.value
    conn.close()
