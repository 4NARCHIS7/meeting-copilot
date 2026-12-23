// Shared building blocks. Every piece of text from the server (transcripts, answers, file
// names) is rendered as a text node: Preact escapes it. No HTML strings are ever inserted,
// so a planted "<img onerror=...>" in a document stays visible text and does nothing.

import { formatTime, RECONNECTED } from "./api.mjs";
import htm from "./vendor/htm.mjs";
import { h } from "./vendor/preact.mjs";
import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";

export const html = htm.bind(h);

// A number that grows each time the server is back after it could not be reached. An effect
// that loads data lists it among its dependencies, so what failed loads again by itself.
export function useReconnects() {
  const [count, setCount] = useState(0);
  useEffect(() => {
    const again = () => setCount((n) => n + 1);
    addEventListener(RECONNECTED, again);
    return () => removeEventListener(RECONNECTED, again);
  }, []);
  return count;
}

export function Spinner({ label = "Загрузка…" }) {
  return html`<span class="spinner" role="status">${label}</span>`;
}

export function ErrorBox({ error }) {
  return error
    ? html`<div class="error" role="alert">${String(error.message || error)}</div>`
    : null;
}

export function Empty({ children }) {
  return html`<p class="empty">${children}</p>`;
}

// In-app link to the place a citation points at.
export function sourceHref(c) {
  if (c.kind === "meeting") return `#/archive/${c.source_id}?t=${Math.floor(c.t_start || 0)}`;
  if (c.kind === "document") return `#/kb/doc/${c.source_id}`;
  return null; // live: the caller scrolls its own transcript
}

// Brings an element to the middle of its list, without the ride for those who asked for less
// motion.
export function showInList(element) {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  element?.scrollIntoView({ block: "center", behavior: calm ? "auto" : "smooth" });
}

// Copy text to clipboard; throws a Russian error message if clipboard access is unavailable.
export async function copyText(text) {
  if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
    throw new Error("Буфер обмена недоступен в этом браузере");
  }
  await navigator.clipboard.writeText(String(text || ""));
  return true;
}

// Validate external URLs returned by the backend (never hardcode external URLs in static JS).
export function safeHttpUrl(url) {
  if (typeof url !== "string" || !url.trim()) return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

// Line icons, 20 x 20, drawn with the text's colour. Decoration: the button names itself.
const ICONS = {
  ask: "M4 15.5V6a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v5.5a2 2 0 0 1-2 2H7.5L4 16.5M10 6.5v4.5M7.75 8.75h4.5",
  call: "M3.5 8.5v3M6.75 5.5v9M10 3v14M13.25 6.5v7M16.5 8.5v3",
  archive: "M3.5 4h13v3.5h-13zM4.75 7.5V16h10.5V7.5M8 10.75h4",
  kb: "M4 4.5A1.5 1.5 0 0 1 5.5 3H16v11.5H5.5A1.5 1.5 0 0 0 4 16zM4 16a1.5 1.5 0 0 0 1.5 1.5H16v-3M7.5 6.75h5",
  panel: "M3.5 4.5h13v11h-13zM8 4.5v11",
  menu: "M3.5 6.5h13M3.5 13.5h13",
  close: "M5 5l10 10M15 5L5 15",
  send: "M10 16V4.5M5 9.5l5-5 5 5",
  copy: "M7.5 7.5h8.5V16H7.5zM12.5 7.5V4H4v8.5h3.5",
  check: "M4 10.5l4 4 8-9",
  trash: "M4 5.75h12M8 5.5V3.75h4V5.5M5.5 5.75l.75 10.5h7.5l.75-10.5M8.5 8.75v4.75M11.5 8.75v4.75",
  edit: "M4 16l.75-3.25L13 4.5l2.5 2.5-8.25 8.25zM11.5 6l2.5 2.5",
  tune: "M3.5 6.5h7M14.5 6.5h2M3.5 13.5h2M9.5 13.5h7M12.5 4.5v4M7.5 11.5v4",
  more: "M5 10h.01M10 10h.01M15 10h.01",
  back: "M12 4.5L6.5 10l5.5 5.5",
  search: "M9 14.5a5.5 5.5 0 1 0 0-11 5.5 5.5 0 0 0 0 11zM13 13l3.5 3.5",
  file: "M5 3h6.5L15 6.5V17H5zM11.5 3v3.5H15",
  sun: "M10 13.25a3.25 3.25 0 1 0 0-6.5 3.25 3.25 0 0 0 0 6.5zM10 2.5v1.75M10 15.75v1.75M2.5 10h1.75M15.75 10h1.75M4.7 4.7l1.25 1.25M14.05 14.05l1.25 1.25M4.7 15.3l1.25-1.25M14.05 5.95l1.25-1.25",
  moon: "M16.5 11.75A6.75 6.75 0 0 1 8.25 3.5a6.75 6.75 0 1 0 8.25 8.25z",
  system: "M3.5 4h13v9h-13zM7.5 16.5h5M10 13v3.5",
};

export function Icon({ name }) {
  return html`<svg class="icon icon-${name}" viewBox="0 0 20 20" width="20" height="20"
    aria-hidden="true"><path d=${ICONS[name]} /></svg>`;
}

// ------------------------------------------------------------------ voices

// «Собеседник», «Собеседник 2» for a voice nobody has named, or the name.
export function speakerName({ label, speaker }) {
  if (!speaker) return label;
  return /^\d+$/.test(speaker) ? `${label} ${speaker}` : speaker;
}

// The people of the meeting other than the user, in the order they first spoke, each with the
// seconds they talked. `key` names the colour (style.css). A side that is one person keeps the
// side's own; of several people each gets one of VOICE_COLOURS, and those after them share the
// neutral "rest" with the lines nobody is known to have said (`speaker` null, not a person).
const VOICE_COLOURS = 5;

export function voicesOf(segments) {
  const voices = [];
  for (const { channel, speaker, label, t_start, t_end } of segments) {
    if (channel === "me") continue;
    let voice = voices.find((v) => v.channel === channel && v.speaker === speaker);
    if (!voice) {
      voice = { channel, speaker, label, seconds: 0 };
      voices.push(voice);
    }
    voice.seconds += t_end - t_start;
  }
  const known = voices.filter((v) => v.speaker);
  for (const voice of voices) {
    const side = known.filter((v) => v.channel === voice.channel);
    const place = side.indexOf(voice);
    voice.person = place >= 0 || !side.length;
    if (voice.person && side.length < 2) voice.key = voice.channel;
    else voice.key = place >= 0 && place < VOICE_COLOURS ? `voice-${place + 1}` : "rest";
  }
  return voices;
}

export const voiceKey = (voices, segment) =>
  voices.find((v) => v.channel === segment.channel && v.speaker === segment.speaker)?.key ||
  segment.channel;

// ------------------------------------------------------------------ who spoke when

// Phrases as [channel, start, end, voice] in seconds -> one SVG path per voice (without one,
// per channel), whatever their number. "them" (and a one-track recording) on the upper lane,
// "me" on the lower.
const TAPE_WIDTH = 1000;
const TAPE_LANE = 10;
const TAPE_GAP = 4;

export function tapePaths(spans, duration, seam = 2) {
  const paths = { them: "", me: "", mixed: "" };
  if (!(duration > 0)) return paths;
  for (const [channel, start, end, voice = channel] of spans) {
    if (!["them", "me", "mixed"].includes(channel)) continue;
    const x = (Math.min(start, duration) / duration) * TAPE_WIDTH;
    const width = Math.max(((Math.min(end, duration) - start) / duration) * TAPE_WIDTH - seam, 1.5);
    const y = channel === "me" ? TAPE_LANE + TAPE_GAP : 0;
    paths[voice] =
      `${paths[voice] || ""}M${x.toFixed(1)} ${y}h${width.toFixed(1)}v${TAPE_LANE}h-${width.toFixed(1)}z`;
  }
  return paths;
}

// The archive's compact form (voice_cells in transcripts.py): one letter per cell.
const CELL_CHANNELS = { m: ["me"], t: ["them"], b: ["me", "them"], x: ["mixed"] };

export function voicesToSpans(voices) {
  const spans = [];
  const open = {};
  [...`${voices || ""}.`].forEach((cell, i) => {
    const now = CELL_CHANNELS[cell] || [];
    for (const channel of ["me", "them", "mixed"]) {
      if (now.includes(channel)) open[channel] ??= i;
      else if (open[channel] != null) {
        spans.push([channel, open[channel], i]);
        delete open[channel];
      }
    }
  });
  return spans;
}

export function Tape({ spans, duration, label = "Кто когда говорил" }) {
  const paths = tapePaths(spans, duration);
  return html`
    <svg class="tape" viewBox=${`0 0 ${TAPE_WIDTH} ${TAPE_LANE * 2 + TAPE_GAP}`}
      preserveAspectRatio="none" role="img" aria-label=${label}>
      ${Object.entries(paths).map(([voice, d]) => html`<path class=${`tape-${voice}`} d=${d} />`)}
    </svg>`;
}

// The big one: lanes with names, marks where something was decided, and a slider over it all,
// so that a click, a drag or the arrow keys move through the meeting.
export function TapePanel({ segments, voices, duration, summary, position, onSeek, live }) {
  if (!segments.length || !(duration > 0)) return null;
  const spans = segments.map((s) => [s.channel, s.t_start, s.t_end, voiceKey(voices, s)]);
  const many = voices.filter((v) => v.channel === "them" && v.person).length > 1;
  const mixed = segments.every((s) => s.channel === "mixed");
  const marks = summary ? [...summary.decisions, ...summary.action_items] : [];
  const at = (t) => `${(Math.min(Math.max(t, 0), duration) / duration) * 100}%`;
  return html`
    <section class=${`tape-panel ${mixed ? "one-lane" : ""}`} aria-label="Лента встречи">
      <div class="tape-names" aria-hidden="true">
        ${
          mixed
            ? html`<span class="speaker-mixed">Запись</span>`
            : html`<span class=${many ? null : "speaker-them"}>${
                many ? "Собеседники" : "Собеседник"
              }</span>`
        }
        ${mixed ? null : html`<span class="speaker-me">Я</span>`}
      </div>
      <div class="tape-track">
        <${Tape} spans=${spans} duration=${duration} />
        ${marks.map(
          (m) => html`<i class="tape-mark" style=${{ left: at(m.t_start) }} title=${m.text}></i>`,
        )}
        ${
          live || position != null
            ? html`<i class="tape-now" style=${{ left: live ? "100%" : at(position) }}></i>`
            : null
        }
        <input class="tape-seek" type="range" min="0" max=${Math.floor(duration)} step="1"
          value=${Math.floor(position ?? 0)} aria-label="Перейти к моменту встречи"
          aria-valuetext=${formatTime(position ?? 0)}
          onInput=${(e) => onSeek(Number(e.currentTarget.value))} />
        <div class="tape-times" aria-hidden="true">
          <span>00:00</span><span>${formatTime(duration / 2)}</span><span>${formatTime(duration)}</span>
        </div>
      </div>
    </section>`;
}

// ------------------------------------------------------------------ menu, tabs

// A "more" button with a list of actions. Closes on a choice, on Escape and on a click outside.
export function Menu({ label, children }) {
  const box = useRef(null);
  useEffect(() => {
    const close = (e) => {
      const menu = box.current;
      if (!menu?.open) return;
      if (e.type === "keydown") {
        if (e.key !== "Escape") return;
        menu.querySelector("summary").focus();
      } else if (menu.contains(e.target) && !e.target.closest("button")) return;
      menu.open = false;
    };
    document.addEventListener("click", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("click", close);
      document.removeEventListener("keydown", close);
    };
  }, []);
  return html`
    <details class="menu" ref=${box}>
      <summary class="icon-button" aria-label=${label} title=${label}><${Icon} name="more" /></summary>
      <div class="menu-list">${children}</div>
    </details>`;
}

// Two or three views of one panel: [[id, label], …].
export function Switch({ label, options, value, onChange }) {
  return html`
    <div class="switch" role="group" aria-label=${label}>${options.map(
      ([id, text]) => html`
      <button type="button" aria-pressed=${value === id ? "true" : "false"}
        onClick=${() => onChange(id)}>${text}</button>`,
    )}</div>`;
}

// ------------------------------------------------------------------ transcript, summary

export function SegmentLine({ segment, voice, highlight, onRef }) {
  const cls = `segment ${highlight ? "highlight" : ""} ${segment.final === false ? "draft" : ""}`;
  return html`
    <li class=${cls} ref=${onRef}>
      <span class="ts">${formatTime(segment.t_start)}</span>
      <span class=${`speaker speaker-${voice}`}>${speakerName(segment)}</span>
      <span class="text">${segment.text}</span>
    </li>`;
}

export function TimeLink({ seconds, onJump }) {
  const label = formatTime(seconds);
  return onJump
    ? html`<button class="time" type="button" title="Показать в расшифровке"
        onClick=${() => onJump(seconds)}>${label}</button>`
    : html`<span class="time">${label}</span>`;
}

export function SummaryView({ summary, onJump }) {
  if (!summary) return null;
  const none = html`<p class="muted">Нет</p>`;
  return html`
    <div class="summary">
      ${
        summary.truncated
          ? html`<p class="notice">Саммари неполное: ответ модели не поместился в лимит длины.
              Части решений и задач может не быть.</p>`
          : null
      }
      ${
        summary.read_from != null
          ? html`<p class="notice">Встреча слишком длинная для одного запроса к модели:
              саммари составлено с <${TimeLink} seconds=${summary.read_from} onJump=${onJump} />,
              начало в него не вошло.</p>`
          : null
      }
      <h3>Главное</h3>
      ${
        summary.points.length
          ? html`<ul class="points">${summary.points.map((p) => html`<li>${p}</li>`)}</ul>`
          : none
      }
      <h3>Решения</h3>
      ${
        summary.decisions.length
          ? html`<ul class="items">${summary.decisions.map(
              (d) => html`
        <li><${TimeLink} seconds=${d.t_start} onJump=${onJump} />
          <div>${d.text}<q class="quote">${d.quote}</q></div></li>`,
            )}</ul>`
          : none
      }
      <h3>Задачи</h3>
      ${
        summary.action_items.length
          ? html`<ul class="items">${summary.action_items.map(
              (a) => html`
        <li><${TimeLink} seconds=${a.t_start} onJump=${onJump} />
          <div><b>${a.owner || "Не назначен"}</b>: ${a.text}
            ${a.due ? html` <span class="due">срок: ${a.due}</span>` : null}
            <q class="quote">${a.quote}</q></div></li>`,
            )}</ul>`
          : none
      }
      <p class="muted small">
        ${
          summary.dropped
            ? `Отброшено пунктов без подтверждающей цитаты: ${summary.dropped}. `
            : null
        }
        ${summary.provider}/${summary.model}
        ${summary.usage?.cost_usd != null ? ` · $${summary.usage.cost_usd.toFixed(5)}` : ""}
      </p>
    </div>`;
}
