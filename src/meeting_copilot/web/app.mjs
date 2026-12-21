// Entry point: the side panel, the page and a hash router (#/ask, #/live, #/archive/<id>?t=...,
// #/kb, #/kb/<section>, #/kb/doc/<id>). Without a hash: the call that is on now, else a question.
// /api/config tells whether this is the public demo; then a banner explains the sandbox and
// the pages offer the free example questions and hide what a visitor cannot change.

import { CONFIG_STALE, CONNECTION, every, getJSON, isReachable, RECONNECTED } from "./api.mjs";
import { ArchiveList, MeetingView } from "./archive.mjs";
import { AskPanel } from "./ask.mjs";
import { DocumentView, KB_SECTIONS, KnowledgePage } from "./kb.mjs";
import { LivePage } from "./live.mjs";
import { reloadMeetings, useMeetingsLoader } from "./meetings.mjs";
import { PHONE, Sidebar } from "./sidebar.mjs";
import { Empty, html, Icon } from "./ui.mjs";
import { render } from "./vendor/preact.mjs";
import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";

const AGENT_POLL_MS = 3000; // how often the app looks for a call from the Mac agent
const SIDEBAR_KEY = "mc_sidebar";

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

// Local mode: the call the Mac agent is recording now, or null.
function useAgentCall(demo) {
  const [call, setCall] = useState(null);
  const had = useRef(false);
  useEffect(() => {
    if (demo) return undefined;
    let gone = false;
    async function look() {
      try {
        const { sessions } = await getJSON("/api/live");
        const found = sessions.find((s) => s.source === "agent" && s.state === "live") || null;
        if (gone) return;
        setCall((now) => (now?.id === found?.id ? now : found));
        if (had.current && !found) reloadMeetings(); // it ended: the archive has it now
        had.current = Boolean(found);
      } catch {
        // Not shown here: a server out of reach is shown on top of the page, which looks for
        // it, and the next look tries again.
      }
    }
    look();
    const stop = every(AGENT_POLL_MS, look);
    return () => {
      gone = true;
      stop();
    };
  }, [demo]);
  return call;
}

function useMedia(query) {
  const [matches, setMatches] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const media = matchMedia(query);
    const update = () => setMatches(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);
  return matches;
}

function storedSidebar() {
  try {
    return localStorage.getItem(SIDEBAR_KEY) !== "hidden";
  } catch {
    return true;
  }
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
    <p class="offline" role="status">Нет связи с сервером${" "}
      <button type="button" class="secondary small" disabled=${looking} onClick=${retry}>
        ${looking ? "Проверяю…" : "Повторить"}</button></p>`;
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
    <div class="page">
      <${Empty}>Такой страницы нет.</${Empty}>
      <p><a href="#/ask">На главную</a></p>
    </div>`;
}

function Page({ route, config, call }) {
  const { tab, parts, params } = route;
  const { demo } = config;
  if (!parts.length || (tab === "ask" && parts.length === 1)) {
    return html`<${AskPanel} title="Что было на встречах?" examples=${demo ? demo.examples : null} />`;
  }
  if (tab === "archive" && parts.length === 2) {
    const id = idFrom(parts[1]);
    if (id == null) return html`<${NotFound} />`;
    const t = Number(params.get("t"));
    // A new view for each meeting: the side panel goes from one straight to another, and an
    // answer that comes late must not land in the wrong one.
    return html`<${MeetingView} key=${id} id=${id} demo=${demo}
      at=${params.has("t") && Number.isFinite(t) ? t : null} />`;
  }
  if (tab === "archive" && parts.length === 1) return html`<${ArchiveList} demo=${demo} />`;
  if (tab === "kb" && parts[1] === "doc" && parts.length === 3) {
    const id = idFrom(parts[2]);
    return id == null ? html`<${NotFound} />` : html`<${DocumentView} id=${id} />`;
  }
  const section = parts[1] || "docs";
  if (tab === "kb" && parts.length <= 2 && KB_SECTIONS.some(([id]) => id === section)) {
    return html`<${KnowledgePage} demo=${demo} section=${section} />`;
  }
  if (tab === "live" && parts.length === 1) {
    return html`<${LivePage} demo=${demo} call=${call} />`;
  }
  return html`<${NotFound} />`;
}

function App() {
  const route = useRoute();
  const config = useConfig();
  const reachable = useReachable();
  const call = useAgentCall(config.demo);
  const phone = useMedia(PHONE);
  const [wide, setWide] = useState(storedSidebar); // the panel on a big screen
  const [over, setOver] = useState(false); // the panel over the page on a phone
  const shown = phone ? over : wide;
  useMeetingsLoader();

  useEffect(() => setOver(false), [route]);

  // Opened without an address (the Mac app does that) while a call is on: that is the page.
  useEffect(() => {
    if (call && !route.parts.length) location.replace("#/live");
  }, [call, route]);

  function toggle(next) {
    if (phone) {
      setOver(next);
      return;
    }
    setWide(next);
    try {
      localStorage.setItem(SIDEBAR_KEY, next ? "shown" : "hidden");
    } catch {
      // storage is off: the choice lasts until the page is closed
    }
  }

  const tab = route.parts.length ? route.tab : "ask";
  const meetingId = tab === "archive" ? idFrom(route.parts[1]) : null;
  return html`
    <div class=${`shell ${shown ? "" : "side-hidden"}`}>
      <${Sidebar} tab=${tab} meetingId=${meetingId} demo=${config.demo} call=${call}
        hidden=${!shown} onHide=${() => toggle(false)} />
      ${
        phone && over
          ? html`<button type="button" class="backdrop" aria-label="Закрыть панель"
              onClick=${() => setOver(false)}></button>`
          : null
      }
      <main data-scroll>
        ${
          shown && !phone
            ? null
            : html`<div class="topbar">
                <button type="button" class="icon-button" title="Показать панель"
                  aria-label="Показать панель" onClick=${() => toggle(true)}>
                  <${Icon} name=${phone ? "menu" : "panel"} /></button>
                <span>Meeting Copilot</span></div>`
        }
        ${reachable ? null : html`<${Offline} />`}
        ${config.demo ? html`<${DemoBanner} demo=${config.demo} />` : null}
        <${Page} route=${route} config=${config} call=${call} />
      </main>
    </div>`;
}

if (typeof document !== "undefined") {
  const root = document.getElementById("app");
  if (root) {
    root.textContent = ""; // drop the "Загрузка…" placeholder: render() would keep it
    render(html`<${App} />`, root);
  }
}
