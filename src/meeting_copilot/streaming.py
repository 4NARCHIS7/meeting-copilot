"""Streaming responses whose generator is always closed, even when the client goes away.

Answers and live sessions are plain (synchronous) generators: they hold an SQLite
connection, a budget reservation, the model's HTTP stream and, in the demo, one of the
limited stream slots. Starlette drives such a body with ``iterate_in_threadpool``, which
never closes it: when a client disconnects mid-stream the generator stays suspended until
the garbage collector finds it - with reference cycles, whenever that happens to run. Five
dropped connections from one address then looked like five open streams (429), and
twenty blocked streaming for everybody.

``ClosingStreamingResponse`` drives the generator itself and closes it in a ``finally``,
shielded from cancellation and in a worker thread: closing runs the generator's own
cleanup (logging an abandoned answer's cost, releasing the slot), which may block.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any, cast

import anyio
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

log = logging.getLogger("meeting_copilot.streaming")

_DONE = object()


async def iterate_closing(iterator: Iterator[str]) -> AsyncGenerator[str, None]:
    """Each ``next()`` in the thread pool (a generator may block), ``close()`` at the end."""
    try:
        while True:
            # Not cancellable while next() runs: the thread finishes its step first, so
            # the generator is never closed while another thread is executing it.
            chunk = await anyio.to_thread.run_sync(next, iterator, _DONE)
            if chunk is _DONE:
                return
            yield cast(str, chunk)
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            with anyio.CancelScope(shield=True):
                try:
                    await anyio.to_thread.run_sync(close)
                except Exception:  # cleanup must not hide why the stream ended
                    log.exception("closing a stream failed")


class ClosingStreamingResponse(StreamingResponse):
    """A StreamingResponse whose body is closed however the response ends: finished,
    failed, cancelled on ``http.disconnect`` or broken by a failed send. A sync iterator
    steps in the thread pool; an async one (it must have ``aclose``) runs in the loop."""

    def __init__(self, content: Iterator[str] | AsyncIterator[str], **kwargs: Any) -> None:
        if isinstance(content, AsyncIterator):
            self._source = cast(AsyncGenerator[str, None], content)
        else:
            self._source = iterate_closing(content)
        super().__init__(self._source, **kwargs)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # A send that failed leaves the generator suspended at a yield: close it now.
            with anyio.CancelScope(shield=True):
                await self._source.aclose()
