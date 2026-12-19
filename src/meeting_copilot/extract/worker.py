"""Parsers and the text recogniser in a separate process.

A parser bug, a document built to exhaust memory or a page that takes forever must not
take down the server or stall indexing, and must not run next to the API keys. So every
Word, PowerPoint, Excel, PDF and picture file is parsed by a worker process that:

* gets an already opened file descriptor over a Unix socket (SCM_RIGHTS), never a path:
  it reads exactly the file the main process opened without following links and checked,
  and a file swapped for a symlink after the check changes nothing;
* starts with an empty environment (no MC_* settings, no keys) and isolated Python (-I);
* runs under resource limits: CPU time per request, address space on Linux, no core
  dumps, no files written;
* is killed when a request takes longer than its time limit, restarted on the next one,
  and replaced after RECYCLE_AFTER requests (parser libraries leak and fragment memory).

Protocol over a socketpair: the parent sends a 4-byte length, a JSON request and the
descriptor; the worker answers with a 4-byte length and a JSON response. Libraries that
print to stdout cannot corrupt it: stdout and stderr are /dev/null.
"""

from __future__ import annotations

import json
import os
import resource
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from typing import Any

from meeting_copilot.constants import MIB
from meeting_copilot.extract import Extracted, ExtractError, Limits

RECYCLE_AFTER = 200
MAX_RESPONSE_BYTES = 64 * MIB
_LEN = struct.Struct("!I")
ADDRESS_SPACE_BYTES = 3 * 2**30  # Linux only: macOS does not enforce RLIMIT_AS


# --------------------------------------------------------------------------- parent


class Extractor:
    """A worker process, started on first use. Thread-safe: requests take turns.

    ``timeout_s``: wall-clock limit per file (and per recognised page); the CPU limit is
    the same number of seconds, so a busy loop dies even if the clock is generous."""

    def __init__(
        self,
        limits: Limits | None = None,
        *,
        timeout_s: float = 60.0,
        ocr_languages: tuple[str, ...] = ("ru-RU", "en-US"),
        grace_s: float = 2.0,
    ) -> None:
        self.limits = limits or Limits()
        self.timeout_s = timeout_s
        self.grace_s = grace_s  # on top of the limit: start-up, reading the file, JSON
        self.ocr_languages = ocr_languages
        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._served = 0
        self._lock = threading.Lock()
        self.restarts = 0  # for tests and the bench: how often a worker had to be replaced

    # -- lifecycle

    def _start(self) -> None:
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        env = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "HOME": os.environ.get("HOME", "/nonexistent"),  # macOS frameworks expect one
            "TMPDIR": os.environ.get("TMPDIR", "/tmp"),  # noqa: S108
        }
        try:
            proc = subprocess.Popen(  # noqa: S603 - our own interpreter and module
                [sys.executable, "-I", "-m", "meeting_copilot.extract.worker", str(child.fileno())],
                pass_fds=[child.fileno()],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,  # Ctrl-C in a terminal goes to us, not to it
            )
        except BaseException:  # no process: our end of the socket would leak
            parent.close()
            raise
        finally:
            child.close()
        self._proc = proc
        self._sock = parent
        self._served = 0

    def _stop(self, *, kill: bool) -> None:
        sock, proc = self._sock, self._proc
        self._sock = self._proc = None
        if sock is not None:
            sock.close()
        if proc is not None:
            if kill:
                proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def close(self) -> None:
        with self._lock:
            self._stop(kill=False)

    def __enter__(self) -> Extractor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- requests

    def extract(self, fd: int, kind: str) -> Extracted:
        """Parse an opened file (read from its start; the descriptor stays open)."""
        result = self._call({"op": "extract", "kind": kind}, fd)
        try:
            return Extracted.from_json(result)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            # The worker parses hostile files: an answer of the wrong shape is a bad file,
            # never a reason to stop the whole pass.
            raise ExtractError("crashed", "the worker's answer is malformed") from exc

    def recognize(self, fd: int, kind: str, page: int) -> str:
        """Recognised text of a picture (page 1) or of one PDF page."""
        result = self._call(
            {"op": "ocr", "kind": kind, "page": page, "languages": list(self.ocr_languages)}, fd
        )
        return str(result["text"])

    def ocr_available(self) -> bool:
        return bool(self._call({"op": "ocr_available"}, None)["available"])

    def _call(self, request: dict[str, Any], fd: int | None) -> dict[str, Any]:
        request = request | {"limits": asdict(self.limits), "timeout_s": self.timeout_s}
        payload = json.dumps(request).encode()
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                if self._proc is not None:
                    self.restarts += 1
                    self._stop(kill=True)
                self._start()
            sock = self._sock
            if sock is None:  # pragma: no cover - _start always sets it
                raise ExtractError("crashed", "the worker did not start")
            deadline = time.monotonic() + self.timeout_s + self.grace_s
            try:
                fds = [fd] if fd is not None else []
                socket.send_fds(sock, [_LEN.pack(len(payload))], fds)
                sock.sendall(payload)
                head = _recv_exact(sock, _LEN.size, deadline)
                (size,) = _LEN.unpack(head)
                if size > MAX_RESPONSE_BYTES:
                    # The unread answer is still in the socket: the next request would read
                    # its bytes as a length. Only a new worker starts in step again.
                    self.restarts += 1
                    self._stop(kill=True)
                    raise ExtractError("too_large", "the worker's answer is too large")
                response = json.loads(_recv_exact(sock, size, deadline))
                if not isinstance(response, dict):
                    raise ValueError("the worker's answer is not an object")  # noqa: TRY004 - handled with json's ValueError
            except TimeoutError:
                self.restarts += 1
                self._stop(kill=True)
                raise ExtractError(
                    "timeout", f"parsing took longer than {self.timeout_s:.0f} s, stopped"
                ) from None
            except (ConnectionError, EOFError, OSError, ValueError) as exc:
                self.restarts += 1
                code = self._proc.poll() if self._proc else None
                self._stop(kill=True)
                why = _exit_reason(code)
                raise ExtractError("crashed", f"the worker died ({why})") from exc
            self._served += 1
            if self._served >= RECYCLE_AFTER:
                self._stop(kill=False)
        if not response.get("ok"):
            raise ExtractError(
                str(response.get("code", "damaged")), str(response.get("error", "error"))
            )
        result = response.get("result")
        if not isinstance(result, dict):
            raise ExtractError("crashed", "the worker's answer is malformed")
        return result


def _recv_exact(sock: socket.socket, n: int, deadline: float) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        sock.settimeout(left)
        chunk = sock.recv(min(n - len(buf), MIB))
        if not chunk:
            raise EOFError("worker closed the socket")
        buf += chunk
    return bytes(buf)


def _exit_reason(code: int | None) -> str:
    if code is None:
        return "unknown"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        return {"SIGXCPU": "CPU time limit", "SIGKILL": "killed"}.get(name, name)
    return f"exit code {code}"


# --------------------------------------------------------------------------- worker


def _limit_resources() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Writes over the file-size limit fail with EFBIG instead of killing the process.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_BYTES, ADDRESS_SPACE_BYTES))


def _set_cpu_budget(seconds: float) -> None:
    """CPU seconds this request may use: the limit is cumulative for the process, so it is
    moved to "used so far + budget" before every request."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    used = usage.ru_utime + usage.ru_stime
    soft = int(used + seconds) + 1
    _, hard = resource.getrlimit(resource.RLIMIT_CPU)
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))


def _allow_file_writes(allow: bool) -> None:
    """Parsers may not write files (an exploit dropping a payload, a library's cache): the
    soft size limit is 0 while a document is parsed. The recogniser needs its caches, so
    the limit is lifted for OCR requests only (Apple's decoders, not ours, read the file)."""
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (hard if allow else 0, hard))


def _read_fd(fd: int, max_bytes: int) -> bytes:
    chunks, total = [], 0
    offset = 0
    while True:
        chunk = os.pread(fd, MIB, offset)
        if not chunk:
            break
        offset += len(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise ExtractError("too_large", f"larger than {max_bytes // MIB} MB")
        chunks.append(chunk)
    return b"".join(chunks)


def _handle(request: dict[str, Any], fd: int | None) -> dict[str, Any]:
    from meeting_copilot.extract import extract_bytes, ocr

    limits = Limits(**request["limits"])
    op = request["op"]
    if op == "ocr_available":
        return {"available": ocr.available()}
    if fd is None:
        raise ExtractError("damaged", "no file")
    data = _read_fd(fd, limits.max_bytes)
    if op == "extract":
        return extract_bytes(data, request["kind"], limits).to_json()
    if op == "ocr":
        languages = tuple(request.get("languages") or ocr.DEFAULT_LANGUAGES)
        text = ocr.recognize(data, request["kind"], int(request["page"]), languages, limits)
        return {"text": text}
    raise ExtractError("unsupported", f"unknown operation {op!r}")


def _serve(sock: socket.socket) -> None:
    while True:
        try:
            head, fds, _flags, _addr = socket.recv_fds(sock, _LEN.size, 1)
        except OSError:
            return
        if not head:
            return  # the parent closed the socket: done
        fd = fds[0] if fds else None
        try:
            if len(head) < _LEN.size:
                head += _recv_exact(sock, _LEN.size - len(head), time.monotonic() + 10)
            (size,) = _LEN.unpack(head)
            request = json.loads(_recv_exact(sock, size, time.monotonic() + 10))
            _set_cpu_budget(float(request.get("timeout_s", 60)))
            _allow_file_writes(request.get("op") != "extract")
            try:
                response = {"ok": True, "result": _handle(request, fd)}
            except ExtractError as exc:
                response = {"ok": False, "code": exc.code, "error": str(exc)}
            except MemoryError:
                response = {"ok": False, "code": "too_large", "error": "out of memory"}
            except RecursionError:
                response = {"ok": False, "code": "damaged", "error": "nested too deeply"}
            except Exception as exc:  # noqa: BLE001 - a parser bug on a hostile file is a bad file
                response = {"ok": False, "code": "damaged", "error": exc.__class__.__name__}
        finally:
            if fd is not None:
                os.close(fd)
        body = json.dumps(response, ensure_ascii=False).encode()
        sock.sendall(_LEN.pack(len(body)) + body)


def main() -> None:
    sock = socket.socket(fileno=int(sys.argv[1]))
    _limit_resources()
    _serve(sock)


if __name__ == "__main__":
    main()
