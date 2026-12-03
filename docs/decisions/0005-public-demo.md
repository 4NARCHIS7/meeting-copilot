# 0005. Public demo: anonymous sandboxes, a hard budget and a zero-cost archive

- Status: accepted
- Date: 2026-12-02

## Context

The web part goes on a public link for a portfolio: anyone, Windows users included, opens
it in a browser, looks at the preloaded archive, uploads a document and asks questions. That
brings risks the local app does not have:
- visitors must not see each other's files, and nobody may change the archive;
- the paid model must have a hard daily cap, also when requests arrive at the same moment;
- a bot must not be able to burn the budget or the server's CPU;
- the demo should still work when the budget is spent.

The server is a small Linux VPS without a GPU; speech-to-text stays on the Mac.

## Decision

**One codebase, `MC_MODE=demo`.** The same app, with extra rules switched on by the mode.

**Anonymous sandboxes instead of accounts.**
- The first response sets a cookie `mc_visitor`: a random 128-bit id plus an HMAC under
  `MC_DEMO_SECRET`. It is HttpOnly, SameSite=Lax, and Secure behind HTTPS.
- The server accepts only ids it signed itself. A forged or missing cookie gives a new
  empty sandbox, so nobody can claim another visitor's id or the archive's name.
- Every meeting, document and search chunk has a `workspace` column (migration 0005).
  The archive is `shared`; a visitor's sandbox is named by their id.
- Every read is limited to `shared` and the visitor's own sandbox. Search filters both
  the full-text and the vector candidates, so other sandboxes are not "hidden", they are
  never candidates. Live sessions and audio jobs are filtered by owner too.
- Writes are allowed only in the visitor's own sandbox. Other visitors' rows answer 404:
  for them they do not exist.
- Document deduplication is per workspace. Otherwise a second visitor's upload of the
  same file would be told "already in the base", which would reveal another visitor's file.
- The sweeper deletes sandbox meetings and documents 24 hours after upload. Their chunks,
  vectors and summaries go with them by ON DELETE CASCADE.

**The daily budget is a lock, not a check.**
- Before: "spent today + worst case <= budget, then call". Two parallel requests could
  both pass that check and both spend.
- Now a call reserves its worst-case cost in one `BEGIN IMMEDIATE` transaction together
  with the check. SQLite runs one such transaction at a time.
- When the call ends, the reservation is swapped for the real cost in the transaction
  that logs the call.
- An abandoned stream (the tab closed mid-answer) is billed by an estimate, so the budget
  does not forget tokens that were probably spent.
- Reservations older than 15 minutes belong to a crashed process and stop counting.
- Test: six parallel questions with room for two worst cases. Exactly two reach the
  model, four are refused before any call.

**Zero-cost archive (`mc seed-demo`).** The configured model runs once over the fictional
corpus and the results are stored:
- the summary of every archive meeting;
- the rolling summaries a live replay shows, at the points where it would refresh them;
- answers to four example questions: a meeting citation, a PDF page, a document with a
  planted prompt injection, and an honest refusal.

After that, replays of the archive and the example buttons call no model. They keep
working when the budget is exhausted, and so does search with its sources. Seeding is
idempotent: a second run computes nothing and costs nothing.

**Abuse limits.** All of them are configurable `MC_DEMO_*` settings:
- per visitor: 20 model questions a day;
- per IP address: 60 model questions a day, so a cleared cookie does not reset the limit
  and an office behind one NAT still works;
- per IP address: 30 changing requests a minute;
- open answer and live streams: 20 in total, 4 per IP. Each stream holds a worker thread;
- sandbox size: 5 documents of at most 2 MB, 300 search chunks. This bounds the CPU spent
  on embeddings, and documents are embedded one at a time. The limits are checked again
  under that indexing lock, so a visitor's parallel uploads cannot all pass them at once;
- audio upload is off: transcription on the server would cost money or CPU;
- Caddy rejects request bodies over 5 MB before they reach the app.

The client address comes from Caddy's `X-Forwarded-For`. Uvicorn trusts that header only
from `MC_FORWARDED_ALLOW_IPS`; in docker-compose the app port is not published, so only
Caddy can reach it.

**Packaging.**
- A two-stage Docker image built on `python:3.12-slim`. The dependencies come from
  `uv.lock`, without dev tools, MLX or Node.
- The e5 model is downloaded at build time at its pinned revision, and the container runs
  with `HF_HUB_OFFLINE=1`.
- The container runs as an unprivileged user on a read-only filesystem with all
  capabilities dropped. `/data` (SQLite) is its only writable path.
- Caddy terminates HTTPS with Let's Encrypt and passes Server-Sent Events through
  unbuffered (`flush_interval -1`).
- Secrets live in `deploy/app.env`, which is not in git and not in the image. The build
  context is an allowlist.

## Consequences

- Rate limits and stream caps are in memory, so the demo must run as one uvicorn process.
  That is enough for a portfolio demo. Several processes would need the limits in SQLite
  or Redis.
- The cookie is the only identity: clearing it loses access to your sandbox. The data
  stays until the sweeper deletes it.
- Cached example answers are about the archive. A visitor's own uploads do not change
  them.
- Example questions are matched exactly, ignoring case, "ё", spacing and a final "?".
  A rephrased question is a normal paid question.
- Docker was not available on the development Mac. The image's runtime was rehearsed
  without Docker:
  - a clean venv built from `uv.lock` without dev tools, with the package installed from
    the built wheel;
  - the image's environment, a read-only offline model cache and no `.env`;
  - curl checks of the cookie, headers, rate limits and SSE.

  The image build itself and Caddy run first on the server.
