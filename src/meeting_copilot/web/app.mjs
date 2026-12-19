// Entry point: three tabs and a hash router (#/live, #/archive/<id>?t=..., #/kb, #/kb/doc/<id>).
// /api/config tells whether this is the public demo; then a banner explains the sandbox and
// the pages offer the free example questions and hide what a visitor cannot change.

import { CONFIG_STALE, CONNECTION, getJSON, isReachable, RECONNECTED } from "./api.mjs";
import { ArchiveList, MeetingView } from "./archive.mjs";
import { DocumentView, KnowledgePage } from "./kb.mjs";
import { LivePage } from "./live.mjs";
import { Empty, html } from "./ui.mjs";
import { render } from "./vendor/preact.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";

const TABS = [
  ["live", "Звонок"],
  ["archive", "Архив встреч"],
  ["kb", "База знаний"],
];

export function parseRoute(hash) {
  const [path, query = ""] = String(hash || "")
    .replace(/^#\/?/, "")
    .split("?");
  const parts = path.split("/").filter(Boolean);
  const params = new URLSearchParams(query);
  return { tab: parts[0] || "live", parts, params };
}

function useRoute() {
  const [route, setRoute] = useState(() => parseRoute(location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseRoute(location.hash));
    addEventListener("hashchange", onChange);
    return () => removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

// Server facts for the UI; reloaded when an answer may have changed them (quota, budget).
function useConfig() {
  const [config, setConfig] = useState({ mode: "local", demo: null });
  useEffect(() => {
    // Without /api/config the UI keeps its local-mode defaults; say why in the console.
    const load = () =>
      getJSON("/api/config")
        .then(setConfig)
        .catch((err) => console.warn("config not loaded:", err));
    load();
    addEventListener(CONFIG_STALE, load);
    addEventListener(RECONNECTED, load);
    return () => {
      removeEventListener(CONFIG_STALE, load);
      removeEventListener(RECONNECTED, load);
    };
  }, []);
  return config;
}

function useReachable() {
  const [ok, setOk] = useState(isReachable);
  useEffect(() => {
    const update = () => setOk(isReachable());
    addEventListener(CONNECTION, update);
    return () => removeEventListener(CONNECTION, update);
  }, []);
  return ok;
}

const LOOK_FIRST_MS = 2000; // the server restarts in a few seconds
const LOOK_MAX_MS = 30000;

// Shown while the server cannot be reached. It looks for the server by itself, soon at first
// and then less often, never from a hidden tab; "Повторить" looks at once. Any answer brings
// the pages back (RECONNECTED), and this goes away.
function Offline() {
  const [looking, setLooking] = useState(false);
  useEffect(() => {
    let delay = LOOK_FIRST_MS;
    let timer;
    const look = async () => {
      if (!document.hidden) {
        try {
          await getJSON("/api/config");
          return;
        } catch {
          delay = Math.min(delay * 2, LOOK_MAX_MS);
        }
      }
      timer = setTimeout(look, delay);
    };
    timer = setTimeout(look, delay);
    return () => clearTimeout(timer);
  }, []);

  async function retry() {
    setLooking(true);
    try {
      await getJSON("/api/config");
    } catch {
      // still away: the message stays
    } finally {
      setLooking(false);
    }
  }

  return html`
    <span class="offline" role="status">Нет связи с сервером${" "}
      <button type="button" class="secondary small" disabled=${looking} onClick=${retry}>
        ${looking ? "Проверяю…" : "Повторить"}</button></span>`;
}

function hoursWord(n) {
  const last = n % 10;
  if (n % 100 >= 11 && n % 100 <= 14) return "часов";
  if (last === 1) return "час";
  if (last >= 2 && last <= 4) return "часа";
  return "часов";
}

function DemoBanner({ demo }) {
  const hours = demo.sandbox_ttl_hours;
  return html`
    <div class="banner" role="note">
      <p><b>Публичное демо.</b> Встречи и документы архива вымышленные.${" "}
        <b>Не загружайте приватные файлы: данные песочницы удаляются через ${hours}${" "}
          ${hoursWord(hours)}.</b>${" "}
        Ваши загрузки видите только вы.</p>
      <p class="small">Вопросов к модели на сегодня: осталось ${demo.questions_left} из${" "}
        ${demo.questions_per_day}.
        Примеры вопросов и проигрывание встреч архива бесплатны и без лимита.</p>
      ${
        demo.budget_exhausted
          ? html`
        <p class="small warn-text">Дневной бюджет на модель исчерпан: сейчас работают примеры
          вопросов, поиск по источникам и проигрывание встреч.</p>`
          : null
      }
    </div>`;
}

// A positive whole number from the address, or null: "#/archive/abc" is not a meeting.
export function idFrom(part) {
  return /^[1-9]\d*$/.test(part || "") ? Number(part) : null;
}

function NotFound() {
  return html`
    <section class="panel">
      <${Empty}>Такой страницы нет.</${Empty}>
      <p><a href="#/live">На главную</a></p>
    </section>`;
}

function Page({ route, config }) {
  const { tab, parts, params } = route;
  if (tab === "archive" && parts.length === 2) {
    const id = idFrom(parts[1]);
    if (id == null) return html`<${NotFound} />`;
    const t = Number(params.get("t"));
    return html`<${MeetingView} id=${id} demo=${config.demo}
      at=${params.has("t") && Number.isFinite(t) ? t : null} />`;
  }
  if (tab === "archive" && parts.length === 1) return html`<${ArchiveList} demo=${config.demo} />`;
  if (tab === "kb" && parts[1] === "doc" && parts.length === 3) {
    const id = idFrom(parts[2]);
    return id == null ? html`<${NotFound} />` : html`<${DocumentView} id=${id} />`;
  }
  if (tab === "kb" && parts.length === 1) return html`<${KnowledgePage} demo=${config.demo} />`;
  if (tab === "live" && parts.length <= 1) return html`<${LivePage} demo=${config.demo} />`;
  return html`<${NotFound} />`;
}

function App() {
  const route = useRoute();
  const config = useConfig();
  const reachable = useReachable();
  return html`
    <header class="top">
      <h1 class="brand">Meeting Copilot</h1>
      <nav aria-label="Разделы">${TABS.map(
        ([id, label]) => html`
        <a href=${`#/${id}`} class=${route.tab === id ? "active" : ""}
          aria-current=${route.tab === id ? "page" : undefined}>${label}</a>`,
      )}</nav>
      ${reachable ? null : html`<${Offline} />`}
      ${config.demo ? html`<span class="badge demo">демо</span>` : null}
    </header>
    ${config.demo ? html`<${DemoBanner} demo=${config.demo} />` : null}
    <main><${Page} route=${route} config=${config} /></main>`;
}

if (typeof document !== "undefined") {
  const root = document.getElementById("app");
  if (root) {
    root.textContent = ""; // drop the "Загрузка…" placeholder: render() would keep it
    render(html`<${App} />`, root);
  }
}
