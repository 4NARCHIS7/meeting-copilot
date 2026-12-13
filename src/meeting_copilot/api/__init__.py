"""HTTP API and the web UI.

Read endpoints are plain JSON; answers and live sessions stream as Server-Sent Events.
The UI (``web/``) is static files served from here: no separate front-end server.

Local-mode protection. The API has no login: it listens on 127.0.0.1 and holds private
meetings. A web page open in the same browser could still try to reach it, so:
* the Host header must be a loopback name (defeats DNS rebinding);
* every request that changes something must carry ``X-MC-Client: web`` and, if the browser
  sends an Origin, come from this very origin. A custom header cannot be sent cross-site
  without a CORS preflight, and no CORS is enabled, so other sites cannot forge it;
* a strict Content-Security-Policy and related headers on every response.

The Mac agent streams a call's audio over a WebSocket (``/api/live/agent``). Browsers can
open WebSockets to any site without CORS, so that route is stricter still: loopback Host
and loopback client address, no ``Origin`` header at all (every browser sends one, the
native agent does not) and ``X-MC-Client: agent``, which a browser cannot set on a
WebSocket. In demo mode the route does not exist and uvicorn serves no WebSockets.

Demo mode (``MC_MODE=demo``, stage 5) is the public web demo behind a reverse proxy:
* every visitor gets an anonymous sandbox (``demo.sandbox``): they see the shared archive
  plus their own uploads, change only their own, and the sandbox is deleted a day later;
* the archive is read-only, and its replays and example answers come from a cache built by
  ``mc seed-demo``, so they cost nothing and keep working when the daily budget is spent;
* limits per IP (changing requests per minute, open streams) and per visitor and IP
  (questions per day) on top of the atomic daily budget.

Layout: ``app`` builds the app (the guard above, static files, the routers in order);
``context`` holds what the routes share; one module per part of the API: ``system``
(UI page, health, config, usage), ``meetings``, ``documents``, ``folders``, ``ask``,
``live`` and ``agent``.
"""

from meeting_copilot.api.app import create_app

__all__ = ["create_app"]
