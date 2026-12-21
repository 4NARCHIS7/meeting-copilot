// Knowledge base: documents, connected folders, audio uploads, IT glossary, retrieval debugger.

import {
  every,
  formatDate,
  getJSON,
  MAX_QUERY_CHARS,
  MAX_TITLE_CHARS,
  send,
  upload,
} from "./api.mjs";
import { reloadMeetings } from "./meetings.mjs";
import { Empty, ErrorBox, html, Icon, Spinner, sourceHref, useReconnects } from "./ui.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";

const DOC_TYPES = ".md,.markdown,.txt,.pdf";
// Local mode reads Office files and scans too (in an isolated worker, see ADR 0007).
const LOCAL_DOC_TYPES = `${DOC_TYPES},.docx,.pptx,.xlsx,.png,.jpg,.jpeg,.heic,.tif,.tiff,.webp`;

// "стр. 3" for documents, "слайд 3" for decks: how citations name a place.
export function placeLabel(kind, page) {
  return page ? `${kind === "pptx" ? "слайд" : "стр."} ${page}` : "";
}
const AUDIO_TYPES = ".wav,.m4a,.mp3,.ogg,.opus,.flac,.aac,.webm";
const JOB_POLL_MS = 1500; // a transcription job: its progress line moves at this pace
const FOLDERS_POLL_MS = 4000; // connected folders: passes run in the background

function SearchDebuggerPanel() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [kind, setKind] = useState("all");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  async function submit(event) {
    event.preventDefault();
    const q = query.trim();
    if (!q || busy) return;
    setBusy(true);
    setError(null);
    try {
      const data = await send("POST", "/api/search", { query: q, k: 6, mode, kind });
      setResult(data);
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  }

  return html`
    <div class="search-debug">
      <form class="search-debug-form" onSubmit=${submit}>
        <input
          type="text"
          maxlength=${MAX_QUERY_CHARS}
          placeholder="Запрос, термин или идентификатор…"
          aria-label="Запрос для проверки поиска"
          value=${query}
          onInput=${(e) => setQuery(e.currentTarget.value)} />
        <select aria-label="Режим поиска" value=${mode}
          onChange=${(e) => setMode(e.currentTarget.value)}>
          <option value="hybrid">Гибридный</option>
          <option value="fts">Полнотекст (FTS)</option>
          <option value="vector">Векторный</option>
        </select>
        <select aria-label="Где искать" value=${kind}
          onChange=${(e) => setKind(e.currentTarget.value)}>
          <option value="all">Везде</option>
          <option value="meeting">Встречи</option>
          <option value="document">Документы</option>
        </select>
        <button type="submit" disabled=${busy || !query.trim()}>
          ${busy ? "Ищу…" : "Найти"}
        </button>
      </form>
      <${ErrorBox} error=${error} />
      ${
        result
          ? html`
          <div class="search-metrics small muted">
            <span>Лучший векторный score:${" "}
              <b>${result.best_vector_score != null ? result.best_vector_score.toFixed(3) : "—"}</b>
            </span>
            <span>Лексическое покрытие:${" "}
              <b>${
                result.lexical_coverage != null
                  ? `${Math.round(result.lexical_coverage * 100)}%`
                  : "—"
              }</b>
            </span>
            <span>Точное совпадение ID: <b>${result.identifier_match ? "да" : "нет"}</b></span>
          </div>
          ${
            result.hits.length
              ? html`<ul class="search-hits">${result.hits.map((h) => {
                  const href = sourceHref(h);
                  return html`
                  <li key=${h.chunk_id} class="search-hit">
                    <div class="search-hit-head">
                      ${
                        href
                          ? html`<a class="cite-title" href=${href}>${h.citation}</a>`
                          : html`<span class="cite-title">${h.citation}</span>`
                      }
                      <div class="search-badges">
                        <span class="badge">
                          ${h.fts_rank != null ? `FTS #${h.fts_rank}` : "FTS —"}
                        </span>
                        <span class="badge">
                          ${h.vector_score != null ? `cos ${h.vector_score.toFixed(3)}` : "cos —"}
                        </span>
                        ${
                          h.identifier_match
                            ? html`<span class="badge mine">точное совпадение ID</span>`
                            : null
                        }
                        <span class="badge">score ${h.score.toFixed(4)}</span>
                      </div>
                    </div>
                    <p class="chunk-text">${h.text}</p>
                  </li>`;
                })}</ul>`
              : html`<${Empty}>Ничего не найдено.</${Empty}>`
          }`
          : null
      }
    </div>`;
}

function GlossaryPanel() {
  const [terms, setTerms] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [editingId, setEditingId] = useState(null);
  const [canonical, setCanonical] = useState("");
  const [variantsText, setVariantsText] = useState("");
  const [previewInput, setPreviewInput] = useState("");
  const [previewOutput, setPreviewOutput] = useState(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const reconnects = useReconnects();

  const load = () =>
    getJSON("/api/glossary")
      .then((d) => {
        setTerms(d.terms);
        setError(null);
      })
      .catch(setError);

  useEffect(() => {
    load();
  }, [reconnects]);

  function startEdit(term) {
    setEditingId(term.id);
    setCanonical(term.canonical);
    setVariantsText((term.variants || []).join(", "));
    setError(null);
  }

  function cancelEdit() {
    setEditingId(null);
    setCanonical("");
    setVariantsText("");
  }

  async function saveTerm(event) {
    event.preventDefault();
    const cleanCanonical = canonical.trim();
    if (!cleanCanonical || busy) return;
    const variants = variantsText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    setBusy(true);
    setError(null);
    try {
      if (editingId != null) {
        await send("PUT", `/api/glossary/${editingId}`, { canonical: cleanCanonical, variants });
      } else {
        await send("POST", "/api/glossary", { canonical: cleanCanonical, variants });
      }
      cancelEdit();
      await load();
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  }

  async function removeTerm(term) {
    if (busy) return;
    if (!confirm(`Удалить термин «${term.canonical}» из глоссария?`)) return;
    setBusy(true);
    setError(null);
    try {
      await send("DELETE", `/api/glossary/${term.id}`);
      if (editingId === term.id) cancelEdit();
      await load();
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy(false);
    }
  }

  async function runPreview(event) {
    event.preventDefault();
    if (!previewInput.trim() || previewBusy) return;
    setPreviewBusy(true);
    setError(null);
    try {
      const data = await send("POST", "/api/glossary/preview", { text: previewInput });
      setPreviewOutput(data.output);
    } catch (exc) {
      setError(exc);
    } finally {
      setPreviewBusy(false);
    }
  }

  return html`
    <div class="glossary">
      <form class="glossary-form" onSubmit=${saveTerm}>
        <input
          type="text"
          placeholder="Канонический термин, например Kubernetes"
          aria-label="Канонический термин"
          value=${canonical}
          onInput=${(e) => setCanonical(e.currentTarget.value)} />
        <input
          type="text"
          placeholder="Варианты через запятую, например кубер, кубернетес"
          aria-label="Варианты термина через запятую"
          value=${variantsText}
          onInput=${(e) => setVariantsText(e.currentTarget.value)} />
        <button type="submit" disabled=${busy || !canonical.trim()}>
          ${editingId != null ? "Сохранить" : "Добавить"}
        </button>
        ${
          editingId != null
            ? html`<button type="button" class="secondary" onClick=${cancelEdit}>Отмена</button>`
            : null
        }
      </form>
      <${ErrorBox} error=${error} />
      ${
        !terms
          ? error
            ? null
            : html`<${Spinner} />`
          : terms.length
            ? html`
            <div class="table-wrap"><table class="table">
              <thead><tr>
                <th>Термин</th>
                <th>Варианты</th>
                <th><span class="sr-only">Действия</span></th>
              </tr></thead>
              <tbody>${terms.map(
                (t) => html`
                <tr key=${t.id}>
                  <td><b>${t.canonical}</b></td>
                  <td>${(t.variants || []).join(", ") || "—"}</td>
                  <td class="glossary-actions">
                    <button type="button" class="icon-button" disabled=${busy} title="Изменить"
                      aria-label=${`Изменить термин «${t.canonical}»`}
                      onClick=${() => startEdit(t)}><${Icon} name="edit" /></button>
                    <button type="button" class="icon-button" disabled=${busy} title="Удалить"
                      aria-label=${`Удалить термин «${t.canonical}»`}
                      onClick=${() => removeTerm(t)}><${Icon} name="trash" /></button>
                  </td>
                </tr>`,
              )}</tbody>
            </table></div>`
            : html`<${Empty}>Терминов пока нет.</${Empty}>`
      }
      <form class="glossary-preview" onSubmit=${runPreview}>
        <input
          type="text"
          placeholder="Фраза для проверки нормализации…"
          aria-label="Текст для проверки глоссария"
          value=${previewInput}
          onInput=${(e) => setPreviewInput(e.currentTarget.value)} />
        <button type="submit" class="secondary" disabled=${previewBusy || !previewInput.trim()}>
          ${previewBusy ? "Проверяю…" : "Проверить на тексте"}
        </button>
      </form>
      ${
        previewOutput != null
          ? html`<p class="small glossary-preview-out">
              <span class="muted">Результат:</span> ${previewOutput}
            </p>`
          : null
      }
    </div>`;
}

function DocumentUpload({ onDone, demo }) {
  const [results, setResults] = useState([]);
  const [busy, setBusy] = useState(null); // "файл i из n" while uploading

  async function handle(files) {
    if (busy || !files.length) return; // one batch at a time: a second drop waits
    const out = [];
    for (const [i, file] of files.entries()) {
      setBusy(files.length > 1 ? `Загружаю файл ${i + 1} из ${files.length}…` : "Загружаю…");
      const form = new FormData();
      form.append("file", file);
      try {
        const { document: d } = await upload("/api/documents", form);
        out.push({
          name: file.name,
          ok: true,
          text: d.created ? `добавлен, фрагментов: ${d.chunks}` : "уже был в базе",
        });
      } catch (exc) {
        out.push({ name: file.name, ok: false, text: exc.message });
      }
    }
    setResults(out);
    setBusy(null);
    onDone();
  }

  return html`
    <div class="upload">
      <label class="drop"
        onDragOver=${(e) => e.preventDefault()}
        onDrop=${(e) => {
          e.preventDefault();
          handle([...e.dataTransfer.files]);
        }}>
        <input type="file" multiple accept=${demo ? DOC_TYPES : LOCAL_DOC_TYPES}
          disabled=${Boolean(busy)}
          onChange=${(e) => {
            handle([...e.currentTarget.files]);
            e.currentTarget.value = "";
          }} />
        <${Icon} name="file" />
        <b>${busy || "Перетащите файлы сюда или выберите"}</b>
        <span class="muted small">${
          demo ? "md, txt, pdf" : "md, txt, pdf, docx, pptx, xlsx, сканы и картинки"
        }</span>
      </label>
      ${
        demo
          ? html`<p class="muted small">В демо: до ${demo.max_documents} файлов
        по ${demo.max_document_mb} МБ. Файлы попадают в вашу песочницу, их видите только вы,
        через ${demo.sandbox_ttl_hours} ч они удаляются.</p>`
          : null
      }
      <ul class="results">${results.map(
        (r) => html`
        <li class=${r.ok ? "ok" : "error"}>${r.name}: ${r.text}</li>`,
      )}</ul>
    </div>`;
}

function AudioUpload() {
  const [title, setTitle] = useState("");
  const [stereo, setStereo] = useState(false);
  const [job, setJob] = useState(null);
  const [error, setError] = useState(null);

  // One timer per job and state: polling replaces the job object every tick, which must not
  // tear the interval down and start it again.
  const jobId = job?.id;
  const jobState = job?.state;
  useEffect(() => {
    if (!jobId || jobState === "done" || jobState === "error") return undefined;
    return every(JOB_POLL_MS, async () => {
      try {
        setJob((await getJSON(`/api/jobs/${jobId}`)).job);
        setError(null);
      } catch (exc) {
        setError(exc);
      }
    });
  }, [jobId, jobState]);

  useEffect(() => {
    if (jobState === "done") reloadMeetings();
  }, [jobState]);

  async function submit(event) {
    event.preventDefault();
    const file = event.currentTarget.elements.audio.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    form.append("title", title);
    form.append("split_stereo", stereo ? "true" : "false");
    setError(null);
    try {
      setJob((await upload("/api/meetings/upload", form)).job);
    } catch (exc) {
      setError(exc);
    }
  }

  return html`
    <form class="card form" onSubmit=${submit}>
      <label>Аудиофайл
        <input type="file" name="audio" accept=${AUDIO_TYPES} required /></label>
      <input type="text" placeholder="Название (необязательно)" maxlength=${MAX_TITLE_CHARS}
        aria-label="Название встречи, необязательно"
        value=${title} onInput=${(e) => setTitle(e.currentTarget.value)} />
      <label class="check"><input type="checkbox" checked=${stereo}
        onChange=${(e) => setStereo(e.currentTarget.checked)} />
        Стерео: левый канал — я, правый — собеседник</label>
      <button type="submit" disabled=${job && (job.state === "queued" || job.state === "running")}>
        Распознать
      </button>
      <${ErrorBox} error=${error} />
      ${
        job
          ? html`<p class=${job.state === "error" ? "error" : "muted"}>${job.title}: ${job.message}
        ${
          job.state === "done"
            ? html` · <a href=${`#/archive/${job.result.meeting_id}`}>открыть встречу</a>`
            : null
        }</p>`
          : null
      }
    </form>`;
}

const FOLDER_STATES = [
  ["indexed", "в поиске"],
  ["ocr", "ждут распознавания"],
  ["skipped", "пропущено"],
  ["failed", "ошибок"],
];

function FolderRow({ folder, onSync }) {
  const [open, setOpen] = useState(false);
  const [problems, setProblems] = useState(null);
  const [error, setError] = useState(null);
  const s = folder.stats;

  // Loaded when opened, and again after every pass while open.
  useEffect(() => {
    if (!open) return;
    getJSON(`/api/folders/${folder.id}`)
      .then((f) => setProblems(f.problems))
      .catch(setError);
  }, [open, folder.id, folder.synced_at]);

  const state = folder.syncing
    ? "проверяется…"
    : folder.queued
      ? "в очереди"
      : folder.synced_at
        ? `проверена ${formatDate(folder.synced_at)}`
        : "ещё не проверялась";
  const folderError = folder.error;

  return html`
    <li class="folder">
      <div class="folder-head">
        <b>${folder.name}</b>
        <button type="button" class="secondary small" disabled=${folder.syncing || folder.queued}
          onClick=${() => onSync(folder)}>Проверить</button>
      </div>
      <p class="muted small folder-path">${folder.path}</p>
      <p class="small">${[
        FOLDER_STATES.filter(([k]) => s[k])
          .map(([k, label]) => `${label}: ${s[k]}`)
          .join(", ") || "файлов нет",
        `фрагментов: ${s.chunks}`,
        s.ocr_pages_pending ? `страниц ждут распознавания: ${s.ocr_pages_pending}` : null,
      ]
        .filter(Boolean)
        .join(" · ")}</p>
      <p class="muted small">${state}${
        folder.sync_ms != null && !folder.syncing
          ? ` за ${(folder.sync_ms / 1000).toFixed(2)} с`
          : ""
      }</p>
      ${folderError ? html`<p class="error small">${folderError}</p>` : null}
      ${
        s.skipped || s.failed || s.ocr
          ? html`
        <button type="button" class="link small" onClick=${() => setOpen(!open)}>
          ${open ? "Скрыть" : "Что не прочитано"}
        </button>`
          : null
      }
      <${ErrorBox} error=${error} />
      ${
        open && problems
          ? html`<ul class="problems small">${problems.map(
              (p) => html`
        <li><span class=${p.status === "failed" ? "warn-text" : ""}>${p.rel_path}</span>
          <span class="muted"> — ${p.reason}</span></li>`,
            )}</ul>`
          : null
      }
    </li>`;
}

function FoldersPanel() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const reconnects = useReconnects();
  const load = () =>
    getJSON("/api/folders")
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch(setError);
  useEffect(() => {
    load();
    return every(FOLDERS_POLL_MS, load);
  }, [reconnects]);

  async function sync(folder) {
    try {
      await send("POST", `/api/folders/${folder.id}/sync`);
      load();
    } catch (exc) {
      setError(exc);
    }
  }

  if (error && !data) return html`<${ErrorBox} error=${error} />`;
  if (!data) return html`<${Spinner} />`;
  return html`
    <div>
      <${ErrorBox} error=${error} />
      ${
        data.folders.length
          ? html`<ul class="folders">${data.folders.map(
              (f) => html`
        <${FolderRow} key=${f.id} folder=${f} onSync=${sync} />`,
            )}</ul>`
          : html`<${Empty}>Папок пока нет.</${Empty}>`
      }
      <p class="muted small">Подключить папку: <code>mc folders add ~/Documents/Проект</code>.
        Изменения ${
          data.watching
            ? "подхватываются сами, пока работает сервер"
            : "видны после «Проверить» или mc folders sync"
        }.
        ${" "}${
          data.ocr
            ? "Сканы и картинки распознаются."
            : "Сканы ждут распознавания: нужен macOS и uv sync --extra ocr."
        }</p>
    </div>`;
}

function DocumentsPanel({ demo }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [removing, setRemoving] = useState(() => new Set()); // ids being deleted now
  const reconnects = useReconnects();
  const load = () =>
    getJSON("/api/documents")
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch(setError);
  useEffect(() => {
    load();
  }, [reconnects]);

  async function remove(doc) {
    if (removing.has(doc.id)) return;
    if (!confirm(`Удалить «${doc.name}» из базы знаний?`)) return;
    setRemoving((ids) => new Set(ids).add(doc.id));
    try {
      await send("DELETE", `/api/documents/${doc.id}`);
      load();
    } catch (exc) {
      setError(exc);
    } finally {
      setRemoving((ids) => {
        const next = new Set(ids);
        next.delete(doc.id);
        return next;
      });
    }
  }

  return html`
    <div>
      <${DocumentUpload} onDone=${load} demo=${demo} />
      <${ErrorBox} error=${error} />
      ${
        !data
          ? error
            ? null
            : html`<${Spinner} />`
          : data.documents.length
            ? html`
        <div class="table-wrap"><table class="table docs-table">
          <thead><tr><th>Файл</th><th>Тип</th><th class="num">Фрагменты</th><th>Добавлен</th>
            <th><span class="sr-only">Действия</span></th></tr></thead>
          <tbody>${data.documents.map(
            (d) => html`
            <tr key=${d.id}>
              <td><a href=${`#/kb/doc/${d.id}`}>${d.name}</a>
                ${demo && !d.shared ? html`<span class="badge mine">ваш</span>` : null}</td>
              <td class="muted">${d.kind}${
                d.pages
                  ? `, ${d.pages} ${
                      d.kind === "pptx" ? "сл." : d.kind === "xlsx" ? "лист." : "стр."
                    }`
                  : ""
              }</td>
              <td class="num">${d.chunks}</td>
              <td class="muted">${formatDate(d.created_at)}</td>
              <td class="row-actions">${
                d.in_folder
                  ? html`<span class="muted small">из папки</span>`
                  : d.editable
                    ? html`<button type="button" class="icon-button" title="Удалить"
                        aria-label=${`Удалить «${d.name}»`}
                        disabled=${removing.has(d.id)} onClick=${() => remove(d)}>
                        <${Icon} name="trash" /></button>`
                    : html`<span class="muted small">архив</span>`
              }</td>
            </tr>`,
          )}</tbody>
        </table></div>`
            : html`<${Empty}>Документов пока нет.</${Empty}>`
      }
      ${
        data
          ? html`<p class="muted small">Всего фрагментов в поиске: ${data.chunks},
        из встреч: ${data.meetings_indexed}. Эмбеддинги: ${data.embedding_model || "—"}</p>`
          : null
      }
    </div>`;
}

// [address, name, who sees it]. The demo has no folders and no glossary of its own, and
// speech-to-text only where the server says so.
export const KB_SECTIONS = [
  ["docs", "Документы", () => true],
  ["folders", "Папки", (demo) => !demo],
  ["audio", "Аудио", (demo) => !demo || demo.audio_upload],
  ["glossary", "Глоссарий", (demo) => !demo],
  ["search", "Проверка поиска", () => true],
];
const KB_LEADS = {
  docs: "По этим файлам Copilot отвечает наравне со встречами.",
  folders: "Файлы из этих папок попадают в поиск сами.",
  audio: "Запись станет встречей в архиве. Аудио удаляется сразу после распознавания.",
  glossary: "Как писать термины, которые распознавание слышит по-разному.",
  search: "Что найдёт поиск по запросу и с какими оценками, без ответа модели.",
};

export function KnowledgePage({ demo, section }) {
  const sections = KB_SECTIONS.filter(([, , shown]) => shown(demo));
  const open = sections.some(([id]) => id === section) ? section : "docs";
  const panel = {
    docs: () => html`<${DocumentsPanel} demo=${demo} />`,
    folders: () => html`<${FoldersPanel} />`,
    audio: () => html`<${AudioUpload} />`,
    glossary: () => html`<${GlossaryPanel} />`,
    search: () => html`<${SearchDebuggerPanel} />`,
  }[open];
  return html`
    <div class="page">
      <h1>База знаний</h1>
      <nav class="tabs" aria-label="Разделы базы знаний">${sections.map(
        ([id, label]) => html`
        <a href=${id === "docs" ? "#/kb" : `#/kb/${id}`}
          aria-current=${id === open ? "page" : undefined}>${label}</a>`,
      )}</nav>
      <p class="lead">${KB_LEADS[open]}</p>
      ${panel()}
    </div>`;
}

export function DocumentView({ id }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const reconnects = useReconnects();
  useEffect(() => {
    getJSON(`/api/documents/${id}`)
      .then((d) => {
        setData(d);
        setError(null);
      })
      .catch(setError);
  }, [id, reconnects]);
  if (error && !data) return html`<div class="page"><${ErrorBox} error=${error} /></div>`;
  if (!data) return html`<div class="page"><${Spinner} /></div>`;
  return html`
    <div class="page narrow">
      <a class="back" href="#/kb"><${Icon} name="back" />База знаний</a>
      <h1>${data.document.name}</h1>
        <ol class="chunks">${data.chunks.map(
          (c) => html`
          <li>
            <p class="muted small">${[placeLabel(data.document.kind, c.page), c.section]
              .filter(Boolean)
              .join(" › ")}</p>
            <p class="chunk-text">${c.text}</p>
          </li>`,
        )}</ol>
    </div>`;
}
