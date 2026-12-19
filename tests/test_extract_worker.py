"""The isolated parsing worker, PDF scanned-page detection, and reading files into
chunks (OCR through the cache)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import date

import pytest
from folder_kit import FakeOcrExtractor, pdf_bytes

from meeting_copilot.bench.office import Sheet, docx_bytes, xlsx_bytes
from meeting_copilot.db import open_db
from meeting_copilot.extract import ExtractError, Limits, extract_bytes, ocr
from meeting_copilot.extract import worker as worker_module
from meeting_copilot.extract.worker import Extractor
from meeting_copilot.kb.reader import OcrCache, hash_fd, read_file
from meeting_copilot.notes import Note


@pytest.fixture
def extractor():
    with Extractor(timeout_s=30) as ex:
        yield ex


def _fd(path):
    return os.open(path, os.O_RDONLY)


def test_worker_parses_an_opened_file(extractor, tmp_path):
    path = tmp_path / "a.docx"
    path.write_bytes(docx_bytes([("h1", "Раздел"), ("p", "Текст.")]))
    fd = _fd(path)
    try:
        out = extractor.extract(fd, "docx")
    finally:
        os.close(fd)
    assert [(p.section, p.text) for p in out.parts] == [("Раздел", "Текст.")]


def test_worker_reads_the_file_that_was_opened_not_what_the_path_names_later(extractor, tmp_path):
    """The descriptor travels to the worker: swapping the path for a link to another file
    after the check changes nothing."""
    path = tmp_path / "a.docx"
    path.write_bytes(docx_bytes([("p", "проверенный файл")]))
    other = tmp_path / "other.docx"
    other.write_bytes(docx_bytes([("p", "подменённый файл")]))
    fd = _fd(path)
    try:
        path.unlink()
        path.symlink_to(other)
        out = extractor.extract(fd, "docx")
    finally:
        os.close(fd)
    assert out.parts[0].text == "проверенный файл"


def test_errors_from_the_worker_carry_their_code(extractor, tmp_path):
    path = tmp_path / "bad.docx"
    path.write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    fd = _fd(path)
    try:
        with pytest.raises(ExtractError) as err:
            extractor.extract(fd, "docx")
    finally:
        os.close(fd)
    assert err.value.code == "damaged"


def test_a_slow_file_is_killed_and_the_next_one_gets_a_fresh_worker(tmp_path):
    rows = [["Колонка А", "Колонка Б"]] + [[f"значение {i}", i] for i in range(60_000)]
    slow = tmp_path / "slow.xlsx"
    slow.write_bytes(xlsx_bytes([Sheet("Много", rows)]))
    quick = tmp_path / "quick.docx"
    quick.write_bytes(docx_bytes([("p", "быстро")]))
    with Extractor(Limits(max_cells=10**6), timeout_s=0.3, grace_s=0) as ex:
        fd = _fd(slow)
        try:
            with pytest.raises(ExtractError) as err:
                ex.extract(fd, "xlsx")
        finally:
            os.close(fd)
        assert err.value.code == "timeout" and ex.restarts == 1
        fd = _fd(quick)
        try:
            assert ex.extract(fd, "docx").parts[0].text == "быстро"
        finally:
            os.close(fd)


def test_a_dead_worker_is_replaced(extractor, tmp_path):
    path = tmp_path / "a.docx"
    path.write_bytes(docx_bytes([("p", "текст")]))
    fd = _fd(path)
    try:
        extractor.extract(fd, "docx")
        extractor._proc.kill()  # a parser crash, the OOM killer, a CPU limit
        extractor._proc.wait()
        assert extractor.extract(fd, "docx").parts[0].text == "текст"
    finally:
        os.close(fd)
    assert extractor.restarts == 1


def test_an_answer_over_the_limit_does_not_spoil_the_next_file(monkeypatch, extractor, tmp_path):
    """The oversized answer is left unread in the socket: the worker is replaced, or the
    next file would read the old answer's bytes as its length and fail too."""
    monkeypatch.setattr(worker_module, "MAX_RESPONSE_BYTES", 20_000)
    big = tmp_path / "big.docx"
    big.write_bytes(docx_bytes([("p", "слово " * 10_000)]))
    small = tmp_path / "small.docx"
    small.write_bytes(docx_bytes([("p", "короткий файл")]))
    for path, expect in ((big, None), (small, "короткий файл"), (small, "короткий файл")):
        fd = _fd(path)
        try:
            if expect is None:
                with pytest.raises(ExtractError) as err:
                    extractor.extract(fd, "docx")
                assert err.value.code == "too_large"
            else:
                assert extractor.extract(fd, "docx").parts[0].text == expect
        finally:
            os.close(fd)
    assert extractor.restarts == 1


def test_workers_are_recycled(monkeypatch, extractor, tmp_path):
    monkeypatch.setattr(worker_module, "RECYCLE_AFTER", 2)
    path = tmp_path / "a.docx"
    path.write_bytes(docx_bytes([("p", "текст")]))
    fd = _fd(path)
    pids = set()
    try:
        for _ in range(4):
            extractor.extract(fd, "docx")
            if extractor._proc is not None:
                pids.add(extractor._proc.pid)
    finally:
        os.close(fd)
    assert len(pids) >= 2


def test_the_worker_starts_with_no_secrets_in_its_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MC_OPENROUTER_API_KEY", "sk-or-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    seen = {}
    real = subprocess.Popen

    def spy(args, **kw):
        seen.update(kw["env"])
        seen["args"] = args
        return real(args, **kw)

    monkeypatch.setattr(subprocess, "Popen", spy)
    path = tmp_path / "a.docx"
    path.write_bytes(docx_bytes([("p", "x")]))
    with Extractor() as ex:
        fd = _fd(path)
        try:
            ex.extract(fd, "docx")
        finally:
            os.close(fd)
    assert not any("KEY" in k or "MC_" in k for k in seen)
    assert seen["args"][:3] == [sys.executable, "-I", "-m"]  # isolated Python


# ------------------------------------------------------------------------- PDF


def test_scanned_pages_are_found_and_typed_pages_kept():
    data = pdf_bytes(["Typed page one about the gateway.", None, "Typed page three."])
    out = extract_bytes(data, "pdf", Limits())
    assert out.pages == 3 and out.ocr_pages == [2]
    assert [p.page for p in out.parts] == [1, 3]


def test_a_blank_page_is_not_a_scan():
    out = extract_bytes(pdf_bytes(["Text.", ""]), "pdf", Limits())
    assert out.ocr_pages == []


# --------------------------------------------------------------- reading to chunks


def test_reading_a_mixed_pdf_fills_scanned_pages_from_ocr_and_caches_them(tmp_path):
    path = tmp_path / "contract.pdf"
    path.write_bytes(pdf_bytes(["Contract terms on page one.", None]))
    conn = open_db(tmp_path / "db.sqlite3")
    cache = OcrCache(conn, "fake")
    with FakeOcrExtractor({("pdf", 2): "Signed by both parties."}) as ex:
        fd = _fd(path)
        try:
            sha, _ = hash_fd(fd, 10**8)
            first = read_file(
                fd, "pdf", "contract.pdf", sha, extractor=ex, recognize=True, cache=cache
            )
            again = read_file(
                fd, "pdf", "contract.pdf", sha, extractor=ex, recognize=True, cache=cache
            )
        finally:
            os.close(fd)
    assert [(c.page, c.text) for c in first.chunks] == [
        (1, "Contract terms on page one."),
        (2, "Signed by both parties."),
    ]
    assert first.ocr_read_now == 1 and again.ocr_read_now == 0  # the second time: from cache
    assert ex.recognized == [("pdf", 2)]
    assert first.chunks[1].search_text.startswith("contract.pdf, стр. 2\n")


def test_without_recognition_scans_are_counted_as_pending(tmp_path):
    path = tmp_path / "scan.pdf"
    path.write_bytes(pdf_bytes([None, None, None]))
    with FakeOcrExtractor() as ex:
        fd = _fd(path)
        try:
            out = read_file(
                fd, "pdf", "scan.pdf", "x", extractor=ex, recognize=False, ocr_max_pages=2
            )
        finally:
            os.close(fd)
    assert out.chunks == [] and out.ocr_total == 2 and out.ocr_pending == 2
    assert out.notes == [Note("ocr_first_pages", 2, 3)]


def test_slides_are_cited_as_slides_and_sheets_by_rows(tmp_path):
    from meeting_copilot.bench.office import Slide, pptx_bytes

    deck = tmp_path / "d.pptx"
    deck.write_bytes(pptx_bytes([Slide("Итоги", ["Релиз 14 декабря."])]))
    book = tmp_path / "b.xlsx"
    book.write_bytes(
        xlsx_bytes(
            [
                Sheet(
                    "Бюджет", [["Статья", "Сумма"], ["Хостинг", 240000], ["Дата", date(2027, 1, 1)]]
                )
            ]
        )
    )
    with Extractor() as ex:
        fd = _fd(deck)
        try:
            (chunk,) = read_file(fd, "pptx", "d.pptx", "x", extractor=ex, recognize=False).chunks
        finally:
            os.close(fd)
        fd = _fd(book)
        try:
            (row,) = read_file(fd, "xlsx", "b.xlsx", "y", extractor=ex, recognize=False).chunks
        finally:
            os.close(fd)
    assert chunk.page == 1 and chunk.section == "Итоги"
    assert chunk.search_text.startswith("d.pptx, слайд 1 › Итоги\n")
    assert row.section == "Бюджет, строки 2–3" and "Статья: Хостинг; Сумма: 240000" in row.text


@pytest.mark.skipif(not ocr.installed(), reason="macOS with the ocr extra only")
def test_vision_reads_a_generated_scan(tmp_path):
    """The real recogniser on a picture made by code (offline, local)."""
    from meeting_copilot.bench.scans import render_page, write_png, write_scanned_pdf

    png = write_png(
        render_page(["Порт шлюза 9443, ответственный Марк."], size_pt=(500, 200)),
        tmp_path / "board.png",
    )
    pdf = write_scanned_pdf([["Кэш профилей переводим на Redis Cluster."]], tmp_path / "s.pdf")
    with Extractor() as ex:
        assert ex.ocr_available()
        for path, kind in ((png, "image"), (pdf, "pdf")):
            fd = _fd(path)
            try:
                text = ex.recognize(fd, kind, 1)
            finally:
                os.close(fd)
            assert ("9443" in text) if kind == "image" else ("Redis Cluster" in text)


def test_a_pixel_bomb_is_refused_before_decoding(tmp_path):
    """A PNG header claiming 100,000 x 100,000 pixels: refused from the header."""
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 100_000, 100_000, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\x00" * 64))
        + chunk(b"IEND", b"")
    )
    path = tmp_path / "bomb.png"
    path.write_bytes(png)
    with Extractor() as ex:
        fd = _fd(path)
        try:
            with pytest.raises(ExtractError) as err:
                ex.extract(fd, "image")  # on every system, from the header
            assert err.value.code == "too_large"
            if ocr.installed():
                with pytest.raises(ExtractError) as err:
                    ex.recognize(fd, "image", 1)
                assert err.value.code == "too_large"
        finally:
            os.close(fd)


@pytest.mark.parametrize(
    ("name", "header", "size"),
    [
        ("gif", b"GIF89a" + (640).to_bytes(2, "little") + (480).to_bytes(2, "little"), (640, 480)),
        (
            "jpeg",
            b"\xff\xd8\xff\xe0\x00\x04ab\xff\xc0\x00\x11\x08"
            + (300).to_bytes(2, "big")
            + (400).to_bytes(2, "big")
            + b"\x03",
            (400, 300),
        ),
        ("unknown", b"II*\x00 a tiff", None),
    ],
)
def test_picture_sizes_from_headers(name, header, size):
    from meeting_copilot.extract import image_size

    assert image_size(header + b"\x00" * 32) == size


# ------------------------------------------------- the worker's side, in this process (T3)
# The worker runs as a separate interpreter, which coverage does not follow: its loop is
# driven here over a socket pair. Process-wide limits (CPU, file size) are not touched.


@pytest.fixture
def served(monkeypatch):
    """Requests to ``worker._serve`` in a thread; returns send(request, fd) -> response."""
    import json
    import socket
    import threading
    from dataclasses import asdict

    monkeypatch.setattr(worker_module, "_set_cpu_budget", lambda seconds: None)
    monkeypatch.setattr(worker_module, "_allow_file_writes", lambda allow: None)
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    thread = threading.Thread(target=worker_module._serve, args=(child,), daemon=True)
    thread.start()

    def send(request, fd=None, limits=None):
        body = json.dumps(request | {"limits": asdict(limits or Limits())}).encode()
        socket.send_fds(parent, [worker_module._LEN.pack(len(body))], [fd] if fd else [])
        if fd is not None:
            os.close(fd)  # the worker got its own copy and closes it
        parent.sendall(body)
        deadline = time.monotonic() + 10
        (size,) = worker_module._LEN.unpack(worker_module._recv_exact(parent, 4, deadline))
        return json.loads(worker_module._recv_exact(parent, size, deadline))

    yield send
    parent.close()  # the worker sees the socket closed and returns
    thread.join(timeout=5)
    child.close()
    assert not thread.is_alive()


def test_the_worker_loop_answers_and_turns_failures_into_codes(served, monkeypatch, tmp_path):
    import meeting_copilot.extract as extract_module

    doc = tmp_path / "a.docx"
    doc.write_bytes(docx_bytes([("p", "Текст.")]))
    answer = served({"op": "extract", "kind": "docx"}, _fd(doc))
    assert answer["ok"] and answer["result"]["parts"][0]["text"] == "Текст."
    assert served({"op": "ocr_available"}) == {"ok": True, "result": {"available": ocr.available()}}
    assert served({"op": "extract", "kind": "docx"})["code"] == "damaged"  # no file sent
    assert served({"op": "rm -rf"}, _fd(doc))["code"] == "unsupported"
    tiny = Limits(max_bytes=10)
    refused = served({"op": "extract", "kind": "docx"}, _fd(doc), limits=tiny)
    assert refused["code"] == "too_large"
    for raised, code, error in (
        (ValueError("bad"), "damaged", "ValueError"),  # a parser bug on a hostile file
        (MemoryError(), "too_large", "out of memory"),
        (RecursionError(), "damaged", "nested too deeply"),
    ):

        def boom(*args, exc=raised):
            raise exc

        monkeypatch.setattr(extract_module, "extract_bytes", boom)
        answer = served({"op": "extract", "kind": "docx"}, _fd(doc))
        assert (answer["ok"], answer["code"], answer["error"]) == (False, code, error)


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (None, "unknown"),
        (-9, "killed"),
        (-24, "CPU time limit"),  # SIGXCPU
        (-200, "signal 200"),
        (3, "exit code 3"),
    ],
)
def test_why_a_worker_died(code, reason):
    assert worker_module._exit_reason(code) == reason


def test_limits_move_with_each_request(monkeypatch):
    import resource

    calls = []
    monkeypatch.setattr(resource, "setrlimit", lambda what, value: calls.append((what, value)))
    worker_module._set_cpu_budget(5.0)
    ((what, (soft, _hard)),) = calls
    used = sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
    assert what == resource.RLIMIT_CPU and used + 5 <= soft <= used + 7
    calls.clear()
    worker_module._allow_file_writes(False)
    worker_module._allow_file_writes(True)
    hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
    assert calls == [(resource.RLIMIT_FSIZE, (0, hard)), (resource.RLIMIT_FSIZE, (hard, hard))]


def test_an_answer_of_the_wrong_shape_is_a_crashed_file(monkeypatch, extractor):
    monkeypatch.setattr(extractor, "_call", lambda request, fd: {"kind": "docx"})
    with pytest.raises(ExtractError) as err:
        extractor.extract(0, "docx")
    assert err.value.code == "crashed"


def test_no_worker_process_leaves_no_socket(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    with Extractor() as ex, pytest.raises(OSError, match="Too many open files"):
        ex.ocr_available()
    assert ex._sock is None and ex._proc is None


def test_ocr_availability_is_asked_of_the_worker(extractor):
    assert extractor.ocr_available() is ocr.available()
