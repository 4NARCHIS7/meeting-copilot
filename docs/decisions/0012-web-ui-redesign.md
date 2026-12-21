# 0012. Web UI: a side panel, the question first, one drawing of who spoke when

- Status: accepted
- Date: 2026-12-21

## Context

The first web UI (ADR 0004) was three tabs over default-looking cards. It worked, and looked
like a form. Asking the archive a question, the thing the product is for, was a box at the
bottom of the knowledge base page. Its owner compared directions on mock-ups of two real
screens and chose the "console" one, a call screen built around a timeline of the two voices,
with the manners of today's assistant apps.

## Decision

**One shell.** A side panel holds four sections (Вопрос, Звонок, Архив, База знаний) and the
meetings grouped by date. It collapses on a wide screen, and slides over the page on a phone.
«Вопрос» is the start page: an empty page with one field, then a conversation. A call from
the Mac agent still opens by itself when the app was opened without an address; on any other page
it shows as a dot in the panel. Old links keep working: `#/live`, `#/archive/42?t=125`, `#/kb/doc/7`.

**The voices carry the colour.** Me is blue, the other side is coral, a one-track recording is
violet. Everything else is neutral. The same colours draw the *tape*: who spoke when, from the
channel and the times of the segments, with no audio involved (none is kept). In a meeting the
tape is also a slider, with dots where something was decided; in the archive every row has a
small one.

**The archive list gets a compact form from the server.** `GET /api/meetings?cards=1` adds
`headline` (the summary's first point) and `voices` (80 characters, one per cell of time).
Sending every meeting's segments instead would mean sending every transcript. Without `cards` the
response is what it was: the MCP server passes it on.

**Themes with `light-dark()`.** Every colour is one custom property with two values; the system
decides, or the switch in the panel (kept in `localStorage`). `theme.js` is a small classic
script in the head, so that a page does not flash in the wrong theme: a module would run after
the first paint, and an inline script is refused by the CSP.

**The font is Onest** (OFL-1.1), a variable font drawn for Cyrillic and Latin together, served
from `web/vendor/` (two files) with recorded checksums, like the libraries. The page still loads
nothing from other hosts.

**The stack stays:** Preact + htm, no build step, the same CSP (ADR 0004).

## Consequences

- `light-dark()` and `:has()` need Safari 17.5, Chrome 123 or Firefox 121 and later. The Mac agent
  needs macOS 15 anyway, which has Safari 18.
- Conversations with the assistant live in the page's memory: they survive moving between
  pages, and a reload starts afresh, as before.
- `docs/media/live-capture.gif` was recorded on a Mac with the old look; the call itself works
  the same.

## Alternatives

- **A component library or Tailwind.** Rejected: both want a build step, or ship far more CSS
  than the 400 lines in use.
- **A real waveform.** Rejected: it needs the audio, and no audio is kept.
