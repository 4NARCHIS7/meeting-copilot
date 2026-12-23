"""``mc serve``: the HTTP API and the web UI."""

from __future__ import annotations

import argparse
import sys
from threading import Thread
from typing import Any

from meeting_copilot.cli.common import SET_PRICES
from meeting_copilot.config import Mode, Settings


def server_options(settings: Settings) -> dict[str, Any]:
    """uvicorn settings that depend on the mode."""
    if settings.mode is Mode.DEMO:
        # The public demo serves no WebSockets at all: the agent route is local-only, and
        # without a WebSocket implementation uvicorn answers an upgrade like any GET (404).
        # Beyond 200 open connections new ones get 503 instead of exhausting threads.
        return {"ws": "none", "limit_concurrency": 200}
    from meeting_copilot.capture.protocol import MAX_MESSAGE_BYTES

    return {"ws": "auto", "ws_max_size": MAX_MESSAGE_BYTES, "limit_concurrency": None}


def cmd_serve(settings: Settings, _args: argparse.Namespace) -> int:
    from meeting_copilot.api import create_app
    from meeting_copilot.rag.llm import LLMError, create_llm
    from meeting_copilot.rag.usage import price_for

    if settings.mode is Mode.DEMO:
        llm = create_llm(settings)  # a missing key stops the server here, not a visitor
        if not llm.local and price_for(llm.provider, llm.model, settings) is None:
            print(
                f"{llm.provider}/{llm.model} has no known price, so the daily budget could"
                f" not cap a public demo. Pick a model with a built-in price or {SET_PRICES}.",
                file=sys.stderr,
            )
            return 2
    else:
        try:
            llm = create_llm(settings)
        except LLMError:
            llm = None  # no key yet: an answer says so itself, search works without one
        if llm and not llm.local and price_for(llm.provider, llm.model, settings) is None:
            print(
                f"Warning: {llm.provider}/{llm.model} has no known price, so its cost is not"
                f" logged and the daily budget does not cap it: {SET_PRICES}.",
                file=sys.stderr,
            )
    from meeting_copilot.jobs import remove_orphan_uploads

    remove_orphan_uploads(settings.data_dir)  # audio of jobs a crash took away
    # Local mode keeps connected folders in step while the server runs (ADR 0007).
    watch = settings.mode is Mode.LOCAL and settings.folders_watch
    app = create_app(settings, watch_folders=watch)
    if settings.mode is Mode.LOCAL and settings.speakers:
        # Loaded ahead: its first download must not hold up the start of a call.
        Thread(target=app.state.ctx.models.speakers, daemon=True).start()
    try:
        return _run_server(app, settings)
    finally:
        if watch:
            app.state.folders.stop()


def _run_server(app, settings: Settings) -> int:
    import uvicorn

    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        # Client address and https from the reverse proxy, only when it is a trusted one.
        proxy_headers=True,
        forwarded_allow_ips=settings.forwarded_allow_ips,
        server_header=False,
        log_level=settings.log_level.lower(),
        **server_options(settings),
    )
    return 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("serve", help="run the HTTP API (and the web UI)")
    p.set_defaults(func=cmd_serve)
