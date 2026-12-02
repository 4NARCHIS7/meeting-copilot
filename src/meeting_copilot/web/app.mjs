// Entry point: three tabs and a hash router (#/live, #/archive/<id>?t=..., #/kb, #/kb/doc/<id>).

import { render } from "./vendor/preact.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";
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

function Page({ route }) {
  const { tab, parts, params } = route;
  if (tab === "archive" && parts[1]) {
    const t = params.get("t");
    return html`<${MeetingView} id=${Number(parts[1])} at=${t == null ? null : Number(t)} />`;
  }
  if (tab === "archive") return html`<${ArchiveList} />`;
  if (tab === "kb" && parts[1] === "doc" && parts[2]) return html`<${DocumentView} id=${Number(parts[2])} />`;
  if (tab === "kb") return html`<${KnowledgePage} />`;
  return html`<${LivePage} />`;
}

function App() {
  const route = useRoute();
  return html`
    <header class="top">
      <span class="brand">Meeting Copilot</span>
      <nav>${TABS.map(([id, label]) => html`
        <a href=${`#/${id}`} class=${route.tab === id ? "active" : ""}>${label}</a>`)}</nav>
    </header>
    <main><${Page} route=${route} /></main>`;
}

const root = document.getElementById("app");
root.textContent = ""; // drop the "Загрузка…" placeholder: render() would keep it
render(html`<${App} />`, root);
