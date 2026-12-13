// Entry point: three tabs and a hash router (#/live, #/archive/<id>?t=..., #/kb, #/kb/doc/<id>).
// /api/config tells whether this is the public demo; then a banner explains the sandbox and
// the pages offer the free example questions and hide what a visitor cannot change.

import { render } from "./vendor/preact.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";
import { CONFIG_STALE, getJSON } from "./api.mjs";
import { ArchiveList, MeetingView } from "./archive.mjs";
import { DocumentView, KnowledgePage } from "./kb.mjs";
import { LivePage } from "./live.mjs";
import { html } from "./ui.mjs";

const TABS = [
  ["live", "Live"],
  ["archive", "Архив встреч"],
  ["kb", "База знаний"],
];

function parseRoute(hash) {
  const [path, query = ""] = hash.replace(/^#\/?/, "").split("?");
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
    return () => removeEventListener(CONFIG_STALE, load);
  }, []);
  return config;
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
        <b>Не загружайте приватные файлы: данные песочницы удаляются через ${hours} ${hoursWord(hours)}.</b>${" "}
        Ваши загрузки видите только вы.</p>
      <p class="small">Вопросов к модели на сегодня: осталось ${demo.questions_left} из ${demo.questions_per_day}.
        Примеры вопросов и проигрывание встреч архива бесплатны и без лимита.</p>
      ${demo.budget_exhausted ? html`
        <p class="small warn-text">Дневной бюджет на модель исчерпан: сейчас работают примеры вопросов,
          поиск по источникам и проигрывание встреч.</p>` : null}
    </div>`;
}

function Page({ route, config }) {
  const { tab, parts, params } = route;
  if (tab === "archive" && parts[1]) {
    const t = params.get("t");
    return html`<${MeetingView} id=${Number(parts[1])} at=${t == null ? null : Number(t)} />`;
  }
  if (tab === "archive") return html`<${ArchiveList} demo=${config.demo} />`;
  if (tab === "kb" && parts[1] === "doc" && parts[2]) return html`<${DocumentView} id=${Number(parts[2])} />`;
  if (tab === "kb") return html`<${KnowledgePage} demo=${config.demo} />`;
  return html`<${LivePage} demo=${config.demo} />`;
}

function App() {
  const route = useRoute();
  const config = useConfig();
  return html`
    <header class="top">
      <span class="brand">Meeting Copilot</span>
      <nav>${TABS.map(([id, label]) => html`
        <a href=${`#/${id}`} class=${route.tab === id ? "active" : ""}>${label}</a>`)}</nav>
      ${config.demo ? html`<span class="badge demo">демо</span>` : null}
    </header>
    ${config.demo ? html`<${DemoBanner} demo=${config.demo} />` : null}
    <main><${Page} route=${route} config=${config} /></main>`;
}

const root = document.getElementById("app");
root.textContent = ""; // drop the "Загрузка…" placeholder: render() would keep it
render(html`<${App} />`, root);
