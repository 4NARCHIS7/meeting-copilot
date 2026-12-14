"""Audit F06: a client that disconnects mid-stream must not leave the stream's generator
(database connection, budget reservation, demo stream slot, model stream) waiting for the
garbage collector. Driven at the ASGI level, the way a server delivers ``http.disconnect``."""

import gc
import json
import threading
import time

import anyio
import pytest

from meeting_copilot.api import create_app
from meeting_copilot.api import live as live_routes
from meeting_copilot.config import load_settings
from meeting_copilot.db import open_db
from meeting_copilot.demo.sandbox import COOKIE, new_visitor_id, sign_visitor
from meeting_copilot.kb.embeddings import FakeEmbedder
from meeting_copilot.kb.store import ingest_document
from meeting_copilot.live import LiveHub
from meeting_copilot.rag.providers.fake import FakeLLM

SECRET = "demo-secret-" + "x" * 32


def disconnect_after_first_chunk(
    app, method: str, path: str, *, host: str, body=None, headers=(), probe=lambda: None
):
    """Call the app like a server whose client goes away once the first chunk arrived,
    while the next chunk is still being written to its (slow) socket. ``probe`` runs in
    the event loop right after the app returns: what it sees is what a running server has
    left behind (the loop's own shutdown would finalize everything)."""
    payload = json.dumps(body).encode() if body is not None else b""

    async def run():
        sent: list[dict] = []
        gone = anyio.Event()
        request = [{"type": "http.request", "body": payload, "more_body": False}]

        async def receive():
            if request:
                return request.pop(0)
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                gone.set()
                await anyio.sleep(0.2)  # a socket that does not drain: cancelled in here

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},  # what uvicorn reports
            "http_version": "1.1",
            "method": method,
            "scheme": "https",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", host.encode()),
                (b"x-mc-client", b"web"),
                (b"content-type", b"application/json"),
                *headers,
            ],
            "client": ("203.0.113.7", 50000),
            "server": (host, 443),
        }
        with anyio.fail_after(10):
            await app(scope, receive, send)
        await anyio.sleep(0.05)  # a few loop turns, as on a server that keeps running
        return sent, probe()

    return anyio.run(run)


@pytest.fixture
def no_gc():
    """Only reference counting: whatever is left for the collector counts as leaked."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


class WatchedLLM(FakeLLM):
    """A model stream that is slow after its first words and records being closed."""

    def __init__(self):
        super().__init__()
        self.closed = threading.Event()

    def stream(self, request):
        try:
            for i, event in enumerate(super().stream(request)):
                if i:
                    time.sleep(0.05)
                yield event
        finally:
            self.closed.set()


def test_a_dropped_answer_closes_the_model_stream_at_once(isolated_env, no_gc):
    settings = load_settings(llm_provider="fake", rag_min_cosine=0.0)
    doc = isolated_env / "release.txt"
    doc.write_text("Релиз мобильного приложения переносим на 14 декабря.", encoding="utf-8")
    ingest_document(open_db(settings.db_path), FakeEmbedder(), doc, max_bytes=2**20)
    llm = WatchedLLM()
    app = create_app(settings, embedder=FakeEmbedder(), llm=llm)

    sent, closed = disconnect_after_first_chunk(
        app,
        "POST",
        "/api/ask",
        host="127.0.0.1:8000",
        body={"question": "Когда релиз?"},
        probe=lambda: llm.closed.wait(1),
    )
    assert sent[0]["status"] == 200
    assert closed, "the answer's generator was left for the garbage collector"


def test_a_dropped_live_stream_gives_its_demo_slot_back(isolated_env, no_gc, monkeypatch):
    monkeypatch.setattr(live_routes, "KEEPALIVE_S", 0.05)
    settings = load_settings(mode="demo", demo_secret=SECRET, llm_provider="fake")
    app = create_app(settings, embedder=FakeEmbedder(), llm=FakeLLM())
    visitor = new_visitor_id()
    session = app.state.hub.create("Созвон", "replay", owner=visitor)
    cookie = (b"cookie", f"{COOKIE}={sign_visitor(SECRET, visitor)}".encode())

    for _ in range(6):  # more than the per-address limit of open streams
        sent, still_open = disconnect_after_first_chunk(
            app,
            "GET",
            f"/api/live/{session.id}/events",
            host="demo.test",
            headers=[cookie],
            probe=app.state.streams.open_streams,
        )
        assert sent[0]["status"] == 200
        assert still_open == 0


def test_an_open_live_stream_holds_no_pool_thread():
    """Audit P4: an open live tab used to keep one of the pool's threads waiting for the
    next event; with every thread taken, its events must still arrive."""
    session = LiveHub().create("Созвон", "replay")

    async def main() -> list[str]:
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        release = threading.Event()
        chunks = []
        async with anyio.create_task_group() as tg:
            tg.start_soon(anyio.to_thread.run_sync, release.wait)  # the only thread, taken
            await anyio.sleep(0.05)
            stream = live_routes.live_stream(session, 0)
            with anyio.fail_after(2):
                chunks.append(await anext(stream))  # retry: ...
                publisher = threading.Thread(target=session.publish, args=("notice", {"n": 1}))
                publisher.start()
                chunks.append(await anext(stream))
                session.end()
                chunks.append(await anext(stream))
                with pytest.raises(StopAsyncIteration):
                    await anext(stream)
            release.set()
        return chunks

    retry, notice, ended = anyio.run(main)
    assert retry.startswith("retry:")
    assert notice.startswith("id: 1\nevent: notice\n")
    assert ended.startswith("id: 2\nevent: status\n")
    assert not session._listeners  # unsubscribed when the stream ended
