"""Abuse limits of the public demo.

* ``RateLimiter``   - changing requests per IP and minute (sliding window, in memory);
* ``StreamLimiter`` - open Server-Sent-Event streams, in total and per IP. Every open stream
  holds a worker thread, so the cap keeps a few slow readers from starving everybody else;
* ``take_quota``    - daily quotas (questions per visitor and IP, uploads per IP), in SQLite,
  atomic; ``give_back_quota`` returns one for a request that was turned down.

In-memory limits assume one server process (the demo runs a single uvicorn worker).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterator
from datetime import UTC, datetime

MAX_STREAMS_PER_IP = 4


class RateLimiter:
    def __init__(
        self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ):
        self.limit = limit
        self.window_s = window_s
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # forget idle addresses, bounded memory
                for k in [
                    k for k, v in self._hits.items() if not v or v[-1] <= now - self.window_s
                ]:
                    del self._hits[k]
            return True


class StreamLimiter:
    def __init__(self, total: int, per_key: int = MAX_STREAMS_PER_IP):
        self.total = total
        self.per_key = per_key
        self._open: dict[str, int] = {}
        self._lock = threading.Lock()

    def acquire(self, key: str) -> bool:
        with self._lock:
            if sum(self._open.values()) >= self.total or self._open.get(key, 0) >= self.per_key:
                return False
            self._open[key] = self._open.get(key, 0) + 1
            return True

    def release(self, key: str) -> None:
        with self._lock:
            left = self._open.get(key, 0) - 1
            if left > 0:
                self._open[key] = left
            else:
                self._open.pop(key, None)

    def open_streams(self) -> int:
        with self._lock:
            return sum(self._open.values())

    def guard(self, key: str, stream: Iterator[str]) -> Iterator[str]:
        """Wrap a response body (already acquired) so the slot is released exactly once,
        whether the stream ends, fails or is dropped unread by a disconnecting client."""
        return _Guarded(stream, lambda: self.release(key))

    def guard_async(self, key: str, stream: AsyncGenerator[str, None]) -> _AsyncGuarded:
        """``guard`` for an async body."""
        return _AsyncGuarded(stream, lambda: self.release(key))


class _Guarded:
    # A plain generator with try/finally would leak the slot when the client disconnects
    # before the first chunk: an unstarted generator never runs its finally block.
    def __init__(self, inner: Iterator[str], on_close: Callable[[], None]):
        self._inner = inner
        self._on_close: Callable[[], None] | None = on_close

    def __iter__(self) -> _Guarded:
        return self

    def __next__(self) -> str:
        try:
            return next(self._inner)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        on_close, self._on_close = self._on_close, None
        if on_close is not None:
            try:
                close = getattr(self._inner, "close", None)
                if close is not None:
                    close()
            finally:
                on_close()

    def __del__(self) -> None:
        self.close()


class _AsyncGuarded:
    """``_Guarded`` for an async body. The response calls ``aclose`` however it ends
    (``ClosingStreamingResponse``), also when the body never started."""

    def __init__(self, inner: AsyncGenerator[str, None], on_close: Callable[[], None]):
        self._inner = inner
        self._on_close: Callable[[], None] | None = on_close

    def __aiter__(self) -> _AsyncGuarded:
        return self

    async def __anext__(self) -> str:
        try:
            return await self._inner.__anext__()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        on_close, self._on_close = self._on_close, None
        if on_close is not None:
            try:
                await self._inner.aclose()
            finally:
                on_close()

    def __del__(self) -> None:
        on_close, self._on_close = self._on_close, None  # aclose never ran
        if on_close is not None:
            on_close()


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def take_quota(conn: sqlite3.Connection, quotas: list[tuple[str, int]]) -> bool:
    """Count one use against every ``(key, daily limit)``; all or nothing.

    False (and nothing counted) when any of the quotas is used up. Atomic under parallel
    requests: the check and the increment run in one BEGIN IMMEDIATE transaction.
    """
    day = _today()
    conn.execute("BEGIN IMMEDIATE")
    try:
        for key, limit in quotas:
            row = conn.execute(
                "SELECT used FROM demo_quota WHERE key = ? AND day = ?", (key, day)
            ).fetchone()
            if (row[0] if row else 0) >= limit:
                conn.execute("ROLLBACK")
                return False
        conn.executemany(
            "INSERT INTO demo_quota (key, day, used) VALUES (?, ?, 1)"
            " ON CONFLICT (key, day) DO UPDATE SET used = used + 1",
            [(key, day) for key, _ in quotas],
        )
        conn.execute("COMMIT")
        return True
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def give_back_quota(conn: sqlite3.Connection, quotas: list[tuple[str, int]]) -> None:
    """Undo one ``take_quota`` of today: the request it paid for was turned down or failed
    before anything was spent (a rejected upload, a question the budget had no room for)."""
    with conn:
        conn.executemany(
            "UPDATE demo_quota SET used = used - 1 WHERE key = ? AND day = ? AND used > 0",
            [(key, _today()) for key, _ in quotas],
        )


def questions_left(conn: sqlite3.Connection, key: str, limit: int) -> int:
    row = conn.execute(
        "SELECT used FROM demo_quota WHERE key = ? AND day = ?", (key, _today())
    ).fetchone()
    return max(0, limit - (row[0] if row else 0))
