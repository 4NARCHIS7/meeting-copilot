# 0004. Web UI: Preact + htm without a build step, local API hardening

- Status: accepted; the screens and the look are superseded by [0012](0012-web-ui-redesign.md)
- Date: 2026-12-02

## Context

The UI has three screens: Live (transcript, rolling summary, questions), the meeting
archive, and the knowledge base with uploads. The same UI goes to a public demo. Node.js is
not installed on the Mac. The UI shows untrusted text: transcripts, uploaded documents and
model answers.

## Decision

**Stack:** Preact 11 + htm 3, vendored as ES modules in `web/vendor/` (about 17 KB, MIT and
Apache-2.0).
- Both packages come from registry.npmjs.org with sha512 integrity checked, and a test
  checks the recorded sha256 of the vendored files.
- There is no Node, no `node_modules` and no build step, so the future Docker image
  needs no Node stage either.
- The trade-off is no TypeScript type checking. It is covered by API tests, static checks
  of the UI code and manual checks in a browser. The components move to Vite + React + TS
  almost unchanged if the UI grows.

**Rendering untrusted text:**
- All server text becomes text nodes, which Preact escapes.
- Answer markers `[N]` are split out and rendered as buttons; no HTML is ever parsed.
- A test forbids `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `dangerouslySetInnerHTML`,
  `document.write`, `eval`, `new Function`, string timers and any external URL in the UI
  code.
- Checked by hand: a document containing `<img onerror>`, `<script>`, `<b>` and a
  `javascript:` link shows them as plain text, and nothing executes.

**Local API hardening.** The API has no login: it listens on 127.0.0.1 and holds private
meetings. Without these measures, any web page open in the same browser could call it.
- The `Host` header must be a loopback name. This blocks DNS rebinding.
- Requests that change data need `X-MC-Client: web`, and an `Origin` header, if present,
  must match the API's own origin. Browsers cannot add a custom header cross-site without
  a CORS preflight, and CORS is not enabled.
- Every response carries `Content-Security-Policy: default-src 'self'; script-src 'self';
  …; frame-ancestors 'none'`, `X-Frame-Options: DENY`, `nosniff` and `no-referrer`. The
  page has no inline scripts.

**Live:** an append-only event log per session, delivered over Server-Sent Events with
resumable ids (`docs/live-protocol.md`). A replay of a stored meeting is the first
producer; the Mac agent will be the second, and the UI stays the same. The rolling summary
runs in a background thread, so the transcript never waits for the model.

**Summaries:** points, decisions and action items, with a provider-neutral text format.
Every decision and item needs a verbatim quote from the transcript; items without one are
dropped, and the timestamp is taken from the utterance holding the quote.

A summary made in one go («Пересоздать саммари») reads up to 240,000 characters of transcript,
hours of talk (changed 2026-12-22; before, 60,000, and only the last hour of a two-hour meeting
was read, without a word about it). A model on this machine and the demo keep 60,000
(`rag/summary.py`). What is longer is read from its latest part, the model is told so, and the
summary carries `read_from`, which the page and the Markdown export show. Such a summary never
replaces one that covers the whole meeting, for example the one a call made refresh by refresh.
The budget reservation counts bytes, about three times the real tokens of Russian text: with a
dear model a meeting of several hours may need a higher `MC_LLM_DAILY_BUDGET_USD`.

**Audio uploads:** a single background worker transcribes one file at a time. The audio
file is deleted as soon as the job ends; only the transcript is kept.

## Known limits

- SSE and the job worker use threads. That is fine for one user. The public demo (next
  stage) needs per-visitor sandboxes, limits, and possibly async streaming.
- Live sessions live in memory and disappear on restart. The client then forgets the
  session id instead of retrying.
- "Contradictions with the knowledge base" in summaries was left out. It needs retrieval
  and a comparison step for each decision, and it would have doubled the stage.
