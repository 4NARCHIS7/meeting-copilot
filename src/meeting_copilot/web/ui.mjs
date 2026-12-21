// Shared building blocks. Every piece of text from the server (transcripts, answers, file
// names) is rendered as a text node: Preact escapes it. No HTML strings are ever inserted,
// so a planted "<img onerror=...>" in a document stays visible text and does nothing.

import { formatTime, RECONNECTED } from "./api.mjs";
import htm from "./vendor/htm.mjs";
import { h } from "./vendor/preact.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";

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

export function Speaker({ segment }) {
  const who = segment.speaker ? `${segment.label} (${segment.speaker})` : segment.label;
  return html`<span class="speaker speaker-${segment.channel}">${who}</span>`;
}

export function SegmentLine({ segment, highlight, onRef }) {
  const cls = `segment ${highlight ? "highlight" : ""} ${segment.final === false ? "draft" : ""}`;
  return html`
    <li class=${cls} ref=${onRef}>
      <span class="ts">${formatTime(segment.t_start)}</span>
      <${Speaker} segment=${segment} />
      <span class="text">${segment.text}</span>
    </li>`;
}

function TimeLink({ seconds, onJump }) {
  const label = formatTime(seconds);
  return onJump
    ? html`<button class="ts link" type="button" onClick=${() => onJump(seconds)}>${label}</button>`
    : html`<span class="ts">${label}</span>`;
}

export function SummaryView({ summary, onJump }) {
  if (!summary) return null;
  const items = (list, render) =>
    list.length ? html`<ul class="items">${list.map(render)}</ul>` : html`<${Empty}>нет</${Empty}>`;
  return html`
    <div class="summary">
      ${
        summary.truncated
          ? html`<p class="notice">Саммари неполное: ответ модели не поместился в лимит длины.
              Части решений и задач может не быть.</p>`
          : null
      }
      <h4>Главное</h4>
      ${items(summary.points, (p) => html`<li>${p}</li>`)}
      <h4>Решения</h4>
      ${items(
        summary.decisions,
        (d) => html`
        <li><${TimeLink} seconds=${d.t_start} onJump=${onJump} /> ${d.text}
          <q class="quote">${d.quote}</q></li>`,
      )}
      <h4>Задачи</h4>
      ${items(
        summary.action_items,
        (a) => html`
        <li><${TimeLink} seconds=${a.t_start} onJump=${onJump} />${" "}
          <b>${a.owner || "не назначен"}</b> — ${a.text}
          ${a.due ? html` <span class="due">срок: ${a.due}</span>` : null}
          <q class="quote">${a.quote}</q></li>`,
      )}
      ${
        summary.dropped
          ? html`<p class="muted">Отброшено пунктов без подтверждающей цитаты: ${summary.dropped}</p>`
          : null
      }
      <p class="muted small">${summary.provider}/${summary.model}
        ${summary.usage?.cost_usd != null ? ` · $${summary.usage.cost_usd.toFixed(5)}` : ""}</p>
    </div>`;
}
