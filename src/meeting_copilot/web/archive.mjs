// Archive: list of meetings, and one meeting with its transcript, summary and questions.
// Citations open "#/archive/<id>?t=<seconds>": the segment at that time is highlighted.

import { formatTime, getJSON, MAX_SPEAKER_CHARS, send } from "./api.mjs";
import { AskPanel } from "./ask.mjs";
import { IssuesPanel } from "./issues.mjs";
import { dayLabel, groupByDate, reloadMeetings, useMeetings } from "./meetings.mjs";
import {
  Empty,
  ErrorBox,
  html,
  Icon,
  Menu,
  SegmentLine,
  Spinner,
  SummaryView,
  Switch,
  showInList,
  speakerName,
  Tape,
  TapePanel,
  useReconnects,
  voiceKey,
  voicesOf,
  voicesToSpans,
} from "./ui.mjs";
import { useEffect, useMemo, useRef, useState } from "./vendor/preact-hooks.mjs";

const BUSY_TEXT = {
  summary: "Генерирую саммари…",
  reindex: "Пересобираю поиск…",
  export: "Готовлю .md…",
  copy: "Копирую…",
  delete: "Удаляю…",
  speaker: "Записываю имя…",
};
const JUMP_DELAY_MS = 50; // a link to a moment scrolls after the transcript is in the page

function MeetingRow({ meeting: m, demo }) {
  const spans = useMemo(() => voicesToSpans(m.voices), [m.voices]);
  return html`
    <li>
      <a class="meeting-row" href=${`#/archive/${m.id}`}>
        <span class="meeting-row-text">
          <b>${m.title}</b>
          ${demo && !m.shared ? html`<span class="badge mine">ваша</span>` : null}
          <span class="muted">${m.headline || "Саммари ещё нет"}</span>
        </span>
        <${Tape} spans=${spans} duration=${m.voices.length} />
        <span class="meeting-row-when">${dayLabel(m.started_at)}
          <span class="muted">${formatTime(m.duration_s)}</span></span>
      </a>
    </li>`;
}

export function ArchiveList({ demo }) {
  const { meetings, error } = useMeetings();
  const [filter, setFilter] = useState("");
  if (error && !meetings) return html`<div class="page"><${ErrorBox} error=${error} /></div>`;
  if (!meetings) return html`<div class="page"><${Spinner} /></div>`;
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  const found = meetings.filter((m) => {
    const text = `${m.title} ${m.headline || ""} ${dayLabel(m.started_at)}`.toLowerCase();
    return words.every((w) => text.includes(w));
  });
  return html`
    <div class="page">
      <header class="page-head">
        <h1>Архив</h1>
        <label class="search"><${Icon} name="search" />
          <input type="search" placeholder="Название, итог или дата" aria-label="Найти встречу"
            value=${filter} onInput=${(e) => setFilter(e.currentTarget.value)} /></label>
      </header>
      ${
        found.length
          ? groupByDate(found).map(
              (group) => html`
        <section>
          <h2 class="group">${group.label}</h2>
          <ul class="meeting-rows">${group.meetings.map(
            (m) => html`<${MeetingRow} key=${m.id} meeting=${m} demo=${demo} />`,
          )}</ul>
        </section>`,
            )
          : meetings.length
            ? html`<${Empty}>Такой встречи нет. По словам из разговора ищет страница
                <a href="#/ask">«Вопрос»</a>.</${Empty}>`
            : html`<${Empty}>Встреч пока нет.</${Empty}>`
      }
    </div>`;
}

// The other people of the meeting, and a name for each of them. Two voices given one name
// become one person: that is also how a person taken for two is put together again.
function People({ voices, busy, onName }) {
  const [naming, setNaming] = useState(null); // the voice whose name is being written
  const [name, setName] = useState("");
  const field = useRef(null);
  useEffect(() => field.current?.focus(), [naming]);
  const people = voices.filter((v) => v.person);
  if (!people.length || (!onName && people.length < 2)) return null;
  const total = people.reduce((sum, v) => sum + v.seconds, 0) || 1;
  const id = (v) => `${v.channel}:${v.speaker}`;

  function open(voice) {
    setNaming(id(voice));
    setName(voice.speaker && speakerName(voice) === voice.speaker ? voice.speaker : "");
  }
  async function save(event, voice) {
    event.preventDefault();
    await onName(voice, name);
    setNaming(null);
  }

  return html`
    <ul class="people" aria-label="Участники, кроме вас">${people.map((v) => {
      const share =
        people.length > 1 ? `${Math.max(1, Math.round((v.seconds / total) * 100))}%` : null;
      const who = html`<i class=${`dot tape-${v.key}`}></i>${speakerName(v)}
        ${share ? html`<span class="muted">${share}</span>` : null}`;
      if (naming === id(v)) {
        return html`
        <li key=${id(v)}><form class="naming" onSubmit=${(e) => save(e, v)}>
          <input type="text" aria-label=${`Имя: ${speakerName(v)}`} placeholder=${speakerName(v)}
            value=${name} maxlength=${MAX_SPEAKER_CHARS} list="people-names" autocomplete="off"
            ref=${field}
            onInput=${(e) => setName(e.currentTarget.value)}
            onKeyDown=${(e) => e.key === "Escape" && setNaming(null)} />
          <button type="submit" class="small" disabled=${busy || !name.trim()}>Назвать</button>
          <button type="button" class="small secondary" onClick=${() => setNaming(null)}>
            Отмена</button>
        </form></li>`;
      }
      return html`<li key=${id(v)}>${
        onName
          ? html`<button type="button" class="chip" disabled=${busy} onClick=${() => open(v)}
              title="Назвать участника">${who}<${Icon} name="edit" /></button>`
          : html`<span class="chip">${who}</span>`
      }</li>`;
    })}
      <datalist id="people-names">${people
        .filter((v) => speakerName(v) === v.speaker && id(v) !== naming)
        .map((v) => html`<option value=${v.speaker}></option>`)}</datalist>
    </ul>`;
}

export function MeetingView({ id, at, demo }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState("");
  const [highlight, setHighlight] = useState(null);
  const [view, setView] = useState("summary");
  const refs = useRef(new Map());
  const reconnects = useReconnects();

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
      segs.find((s) => s.t_start === seconds) || // exact: voices overlap
      segs.find((s) => s.t_start <= seconds && seconds < s.t_end) ||
      segs.find((s) => s.t_start >= seconds) ||
      segs[segs.length - 1];
    if (!target) return;
    setHighlight(target.id);
    showInList(refs.current.get(target.id));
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
      reloadMeetings();
    });
  const nameSpeaker = ({ channel, speaker }, name) =>
    run("speaker", async () => {
      try {
        await send("POST", `/api/meetings/${id}/speakers`, { channel, speaker, name });
      } finally {
        // Named even if the search could not be brought up to date.
        setData(await getJSON(`/api/meetings/${id}`));
      }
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
      reloadMeetings();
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

  if (error && !data) return html`<div class="page"><${ErrorBox} error=${error} /></div>`;
  if (!data) return html`<div class="page"><${Spinner} /></div>`;
  const m = data.meeting;
  const position = data.segments.find((s) => s.id === highlight)?.t_start ?? null;
  const canIssue = !demo && m.editable;
  const summaryLabel =
    busy === "summary" ? "Генерирую…" : data.summary ? "Пересоздать саммари" : "Сделать саммари";
  // One summary per meeting in the demo: there is nothing to make again.
  const canSummarize = m.editable && !(demo && data.summary);
  const voices = voicesOf(data.segments);
  const duration = m.duration_s || data.segments[data.segments.length - 1]?.t_end || 0;
  return html`
    <div class="split">
      <div class="split-main">
        <header class="page-head">
          <div>
            <h1>${m.title}</h1>
            <p class="muted meta">${[
              dayLabel(m.started_at),
              formatTime(m.duration_s),
              m.source_name,
              m.stt_engine,
            ]
              .filter(Boolean)
              .map((text, i) => html`${i ? " · " : ""}<span>${text}</span>`)}</p>
          </div>
          ${
            canSummarize && !data.summary
              ? html`<button type="button" disabled=${!!busy} onClick=${summarize}>
                  ${summaryLabel}</button>`
              : null
          }
          <${Menu} label="Действия со встречей">
            <button type="button" disabled=${!!busy} onClick=${downloadMarkdown}>
              Скачать .md</button>
            <button type="button" disabled=${!!busy} onClick=${copyMarkdown}>
              Копировать Markdown</button>
            ${
              canSummarize && data.summary
                ? html`<button type="button" disabled=${!!busy} onClick=${summarize}>
                    ${summaryLabel}</button>`
                : null
            }
            ${
              m.editable
                ? html`
              <button type="button" disabled=${!!busy} onClick=${reindex}
                title="Применить текущий глоссарий к сырому тексту и пересобрать поиск">
                Переиндексировать</button>
              <button type="button" class="danger" disabled=${!!busy} onClick=${remove}>
                Удалить встречу</button>`
                : null
            }
          </${Menu}>
        </header>
        ${
          !m.editable
            ? html`<p class="muted small">
                Встреча демо-архива: только для чтения, саммари подготовлено заранее.</p>`
            : null
        }
        <${ErrorBox} error=${error} />
        <p class="ok" role="status">${BUSY_TEXT[busy] || message}</p>
        <${TapePanel} segments=${data.segments} voices=${voices} duration=${duration}
          summary=${data.summary} position=${position} onSeek=${jump} />
        <${People} voices=${voices} busy=${!!busy} onName=${m.editable ? nameSpeaker : null} />
        <div class="transcript">
          <ol class="segments" aria-label="Расшифровка">${data.segments.map(
            (s) => html`
            <${SegmentLine} key=${s.id} segment=${s} voice=${voiceKey(voices, s)}
              highlight=${highlight === s.id}
              onRef=${(el) => (el ? refs.current.set(s.id, el) : refs.current.delete(s.id))} />`,
          )}
          </ol>
        </div>
      </div>
      <aside class="split-side">
        <${Switch} label="Что показать" value=${view} onChange=${setView}
          options=${[
            ["summary", "Саммари"],
            ["ask", "Вопросы"],
            ...(canIssue ? [["issues", "Задачи в GitHub"]] : []),
          ]} />
        <${AskPanel} meetingId=${m.id} onJump=${jump}
          showThread=${view === "ask"} onAsk=${() => setView("ask")}
          placeholder="Спросить об этой встрече"
          hint=${html`Ответ берётся только из этой встречи. По всему архиву ищет страница${" "}
            <a href="#/ask">«Вопрос»</a>.`}>
          <div hidden=${view !== "summary"}>${
            data.summary
              ? html`<${SummaryView} summary=${data.summary} onJump=${jump} />`
              : html`<p class="muted">Саммари ещё нет.</p>`
          }</div>
          ${
            // Hidden, not removed: a draft being edited must survive a look at the summary.
            canIssue
              ? html`<div hidden=${view !== "issues"}>
                  <${IssuesPanel} meetingId=${m.id} summary=${data.summary} /></div>`
              : null
          }
        </${AskPanel}>
      </aside>
    </div>`;
}
