// The side panel: sections, the meetings by date, the theme. On a phone it slides over the page.

import { groupByDate, useMeetings } from "./meetings.mjs";
import { html, Icon } from "./ui.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";

export const SECTIONS = [
  ["ask", "Вопрос"],
  ["live", "Звонок"],
  ["archive", "Архив"],
  ["kb", "База знаний"],
];
const THEMES = [
  [null, "system", "Тема как в системе"],
  ["light", "light", "Светлая тема"],
  ["dark", "dark", "Тёмная тема"],
];
const THEME_KEY = "mc_theme"; // read by theme.js before the first paint
const THEME_ICONS = { system: "system", light: "sun", dark: "moon" };

function ThemeSwitch() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || null);
  function choose(next) {
    setTheme(next);
    if (next) document.documentElement.dataset.theme = next;
    else delete document.documentElement.dataset.theme;
    try {
      if (next) localStorage.setItem(THEME_KEY, next);
      else localStorage.removeItem(THEME_KEY);
    } catch {
      // storage is off: the choice lasts until the page is closed
    }
  }
  return html`
    <div class="switch themes" role="group" aria-label="Тема">${THEMES.map(
      ([value, id, label]) => html`
      <button type="button" title=${label} aria-label=${label}
        aria-pressed=${theme === value ? "true" : "false"} onClick=${() => choose(value)}>
        <${Icon} name=${THEME_ICONS[id]} /></button>`,
    )}</div>`;
}

function MeetingLinks({ current, demo }) {
  const { meetings } = useMeetings();
  if (!meetings?.length) return null;
  return html`
    <nav class="side-meetings" aria-label="Встречи">${groupByDate(meetings).map(
      (group) => html`
      <section>
        <h2>${group.label}</h2>
        ${group.meetings.map(
          (m) => html`
          <a key=${m.id} href=${`#/archive/${m.id}`} title=${m.title}
            aria-current=${m.id === current ? "page" : undefined}>
            <span>${m.title}</span>
            ${demo && !m.shared ? html`<span class="badge mine">ваша</span>` : null}</a>`,
        )}
      </section>`,
    )}</nav>`;
}

export function Sidebar({ tab, meetingId, demo, call, hidden, onHide }) {
  // On a phone the panel covers the page: Escape puts it away.
  useEffect(() => {
    if (hidden) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape" && matchMedia(PHONE).matches) onHide();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [hidden]);
  return html`
    <aside class="sidebar" inert=${hidden}>
      <div class="side-top">
        <a class="brand" href="#/ask">
          <svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true">
            <path class="tape-them" d="M2 4h8v5H2zM12 4h6v5h-6z" />
            <path class="tape-me" d="M5 11h9v5H5z" />
          </svg>
          Meeting Copilot</a>
        <button type="button" class="icon-button" title="Скрыть панель" aria-label="Скрыть панель"
          onClick=${onHide}><${Icon} name="panel" /></button>
      </div>
      <nav class="side-nav" aria-label="Разделы">${SECTIONS.map(
        ([id, label]) => html`
        <a href=${`#/${id}`} aria-current=${tab === id && !meetingId ? "page" : undefined}>
          <${Icon} name=${id === "live" ? "call" : id} /><span>${label}</span>
          ${
            id === "live" && call
              ? html`<i class="live-dot" role="img" aria-label="идёт звонок"></i>`
              : null
          }</a>`,
      )}</nav>
      <${MeetingLinks} current=${meetingId} demo=${demo} />
      <footer class="side-foot"><${ThemeSwitch} /></footer>
    </aside>`;
}

export const PHONE = "(max-width: 860px)";
