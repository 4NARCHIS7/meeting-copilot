// Archive: list of meetings, and one meeting with its transcript and summary.
// Citations open "#/archive/<id>?t=<seconds>": the segment at that time is highlighted.

import { formatDate, formatTime, getJSON, send } from "./api.mjs";
import { IssuesPanel } from "./issues.mjs";
import { Empty, ErrorBox, html, SegmentLine, Spinner, SummaryView, useReconnects } from "./ui.mjs";
import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";

const JUMP_DELAY_MS = 50; // a link to a moment scrolls after the transcript is in the page

export function ArchiveList({ demo }) {
  const [meetings, setMeetings] = useState(null);
  const [error, setError] = useState(null);
  const reconnects = useReconnects();
  useEffect(() => {
    getJSON("/api/meetings")
      .then((d) => {
        setMeetings(d.meetings);
        setError(null);
      })
      .catch(setError);
  }, [reconnects]);
  if (error && !meetings) return html`<${ErrorBox} error=${error} />`;
  if (!meetings) return html`<${Spinner} />`;
  if (!meetings.length) return html`<${Empty}>Встреч пока нет.</${Empty}>`;
  return html`
    <section class="panel">
      <div class="table-wrap"><table class="table">
        <thead>
          <tr>
            <th>Встреча</th><th>Дата</th><th>Длительность</th><th>Реплик</th><th>Саммари</th>
          </tr>
        </thead>
        <tbody>${meetings.map(
          (m) => html`
          <tr>
            <td><a href=${`#/archive/${m.id}`}>${m.title}</a>
              ${demo && !m.shared ? html`<span class="badge mine">ваша</span>` : null}</td>
            <td>${formatDate(m.started_at)}</td>
            <td>${formatTime(m.duration_s)}</td>
            <td>${m.segments}</td>
            <td>${m.has_summary ? "есть" : "—"}</td>
          </tr>`,
        )}</tbody>
      </table></div>
    </section>`;
}

export function MeetingView({ id, at, demo }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState("");
  const [highlight, setHighlight] = useState(null);
  const refs = useRef(new Map());
  const reconnects = useReconnects();

  useEffect(() => {
    setData(null);
    setError(null);
  }, [id]);
  useEffect(() => {
    getJSON(`/api/meetings/${id}`)
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch(setError);
  }, [id, reconnects]);

  function jump(seconds) {
    if (!data) return;
    const segs = data.segments;
    const target =
      segs.find((s) => s.t_start <= seconds && seconds < s.t_end) ||
      segs.find((s) => s.t_start >= seconds) ||
      segs[segs.length - 1];
    if (!target) return;
    setHighlight(target.id);
    refs.current.get(target.id)?.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  useEffect(() => {
    if (!data || at == null) return undefined;
    const timer = setTimeout(() => jump(at), JUMP_DELAY_MS);
    return () => clearTimeout(timer);
  }, [data, at]);

  async function run(label, action) {
    setBusy(label);
    setError(null);
    setMessage("");
    try {
      await action();
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy("");
    }
  }

  const summarize = () =>
    run("summary", async () => {
      const { summary } = await send("POST", `/api/meetings/${id}/summary`);
      setData((d) => ({ ...d, summary }));
    });
  const reindex = () =>
    run("reindex", async () => {
      const r = await send("POST", `/api/meetings/${id}/reindex?apply_glossary=true`);
      // The glossary may have rewritten segment text: show the fresh transcript at once.
      setData(await getJSON(`/api/meetings/${id}`));
      setMessage(`Переиндексировано: ${r.chunks} фрагментов.`);
    });
  const remove = () => {
    if (!confirm("Удалить встречу вместе с транскриптом и индексом?")) return;
    run("delete", async () => {
      await send("DELETE", `/api/meetings/${id}`);
      location.hash = "#/archive";
    });
  };

  async function fetchMarkdown() {
    const response = await fetch(`/api/meetings/${id}/export?format=md`);
    if (!response.ok) {
      let detail = `Ошибка экспорта (HTTP ${response.status})`;
      try {
        const body = await response.json();
        if (typeof body.detail === "string") detail = body.detail;
      } catch {
        // non-JSON response: keep status text
      }
      throw new Error(detail);
    }
    return response.text();
  }

  const downloadMarkdown = () =>
    run("export", async () => {
      const md = await fetchMarkdown();
      const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `meeting-${id}.md`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });

  const copyMarkdown = () =>
    run("copy", async () => {
      const md = await fetchMarkdown();
      if (typeof navigator.clipboard?.writeText !== "function") {
        throw new Error("Буфер обмена недоступен в этом браузере");
      }
      await navigator.clipboard.writeText(md);
      setMessage("Markdown скопирован в буфер обмена.");
    });

  if (error && !data) return html`<${ErrorBox} error=${error} />`;
  if (!data) return html`<${Spinner} />`;
  const m = data.meeting;
  return html`
    <div class="meeting">
      <p><a href="#/archive">← Все встречи</a></p>
      <header class="panel meeting-head">
        <h2>${m.title}</h2>
        <p class="muted">${formatDate(m.started_at)} · ${formatTime(m.duration_s)}
          ${m.source_name ? ` · ${m.source_name}` : ""} · ${m.stt_engine}</p>
        <div class="actions">
          ${
            m.editable
              ? html`
            ${
              demo && data.summary
                ? null
                : html`
            <button type="button" disabled=${!!busy} onClick=${summarize}>
              ${
                busy === "summary"
                  ? "Генерирую…"
                  : data.summary
                    ? "Пересоздать саммари"
                    : "Сделать саммари"
              }
            </button>`
            }
            <button type="button" class="secondary" disabled=${!!busy} onClick=${reindex}
              title="Применить текущий глоссарий к сырому тексту и пересобрать поиск">
              Переиндексировать
            </button>
            <button type="button" class="danger" disabled=${!!busy} onClick=${remove}>
              Удалить
            </button>`
              : null
          }
          <button type="button" class="secondary" disabled=${!!busy} onClick=${downloadMarkdown}>
            ${busy === "export" ? "Готовлю .md…" : "Скачать .md"}</button>
          <button type="button" class="secondary" disabled=${!!busy} onClick=${copyMarkdown}>
            ${busy === "copy" ? "Копирую…" : "Копировать Markdown"}</button>
        </div>
        ${
          !m.editable
            ? html`
          <p class="muted small">
            Встреча демо-архива: только для чтения, саммари подготовлено заранее.
          </p>`
            : null
        }
        <${ErrorBox} error=${error} />
        ${message ? html`<p class="ok">${message}</p>` : null}
      </header>
      <div class="meeting-grid">
        <section class="panel transcript">
          <h3>Транскрипт</h3>
          <ol class="segments">${data.segments.map(
            (s) => html`
            <${SegmentLine} key=${s.id} segment=${s} highlight=${highlight === s.id}
              onRef=${(el) => (el ? refs.current.set(s.id, el) : refs.current.delete(s.id))} />`,
          )}
          </ol>
        </section>
        <aside class="panel">
          <h3>Саммари</h3>
          ${
            data.summary
              ? html`<${SummaryView} summary=${data.summary} onJump=${jump} />`
              : html`<p class="muted">Саммари ещё нет.</p>`
          }
        </aside>
      </div>
      ${
        !demo && m.editable
          ? html`<${IssuesPanel} meetingId=${m.id} hasSummary=${!!data.summary} />`
          : null
      }
    </div>`;
}
