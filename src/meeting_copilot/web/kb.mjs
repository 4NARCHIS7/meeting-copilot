// Knowledge base: documents, uploads (documents and meeting audio), questions to the base.

import { every, formatDate, getJSON, MAX_TITLE_CHARS, send, upload } from "./api.mjs";
import { AskPanel } from "./ask.mjs";
import { Empty, ErrorBox, html, Spinner, useReconnects } from "./ui.mjs";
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
        <input type="file" multiple accept=${demo ? DOC_TYPES : LOCAL_DOC_TYPES} disabled=${Boolean(busy)}
          onChange=${(e) => {
            handle([...e.currentTarget.files]);
            e.currentTarget.value = "";
          }} />
        ${
          busy ||
          (demo
            ? "Перетащите .md / .txt / .pdf или нажмите, чтобы выбрать"
            : "Перетащите .md / .txt / .pdf / .docx / .pptx / .xlsx / сканы или нажмите, чтобы выбрать")
        }
      </label>
      ${
        demo
          ? html`<p class="muted small">В демо: до ${demo.max_documents} файлов по ${demo.max_document_mb} МБ.
        Файлы попадают в вашу песочницу, их видите только вы, через ${demo.sandbox_ttl_hours} ч они удаляются.</p>`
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
    <form class="audio-form" onSubmit=${submit}>
      <input type="file" name="audio" accept=${AUDIO_TYPES} required aria-label="Аудиофайл встречи" />
      <input type="text" placeholder="Название (необязательно)" maxlength=${MAX_TITLE_CHARS}
        aria-label="Название встречи, необязательно"
        value=${title} onInput=${(e) => setTitle(e.currentTarget.value)} />
      <label class="check"><input type="checkbox" checked=${stereo}
        onChange=${(e) => setStereo(e.currentTarget.checked)} />
        стерео: левый канал — я, правый — собеседник</label>
      <button type="submit" disabled=${job && (job.state === "queued" || job.state === "running")}>Распознать</button>
      <${ErrorBox} error=${error} />
      ${
        job
          ? html`<p class=${job.state === "error" ? "error" : "muted"}>${job.title}: ${job.message}
        ${job.state === "done" ? html` · <a href=${`#/archive/${job.result.meeting_id}`}>открыть встречу</a>` : null}</p>`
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
  return html`
    <li class="folder">
      <div class="folder-head">
        <b>${folder.name}</b>
        <button type="button" class="small" disabled=${folder.syncing || folder.queued}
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
      <p class="muted small">${state}${folder.sync_ms != null && !folder.syncing ? ` за ${(folder.sync_ms / 1000).toFixed(2)} с` : ""}</p>
      ${folder.error ? html`<p class="error small">${folder.error}</p>` : null}
      ${
        s.skipped || s.failed || s.ocr
          ? html`
        <button type="button" class="link small" onClick=${() => setOpen(!open)}>${open ? "Скрыть" : "Что не прочитано"}</button>`
          : null
      }
      <${ErrorBox} error=${error} />
      ${
        open && problems
          ? html`<ul class="problems small">${problems.map(
              (p) => html`
        <li><span class=${p.status === "failed" ? "warn-text" : ""}>${p.rel_path}</span>
          <span class="muted"> — ${p.reason || p.status}</span></li>`,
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
        Изменения ${data.watching ? "подхватываются сами, пока работает сервер" : "видны после «Проверить» или mc folders sync"}.
        ${" "}${data.ocr ? "Сканы и картинки распознаются." : "Сканы ждут распознавания: нужен macOS и uv sync --extra ocr."}</p>
    </div>`;
}

export function KnowledgePage({ demo }) {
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
  const showAudio = !demo || demo.audio_upload; // the demo has no speech-to-text by default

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
    <div class="kb">
      <section class="panel">
        <h3>Спросить базу знаний</h3>
        <${AskPanel} examples=${demo ? demo.examples : null} />
      </section>
      <div class=${showAudio || !demo ? "kb-grid" : ""}>
        <section class="panel">
          <h3>Документы</h3>
          <${DocumentUpload} onDone=${load} demo=${demo} />
          <${ErrorBox} error=${error} />
          ${
            !data
              ? error
                ? null
                : html`<${Spinner} />`
              : data.documents.length
                ? html`
            <div class="table-wrap"><table class="table">
              <thead><tr><th>Файл</th><th>Тип</th><th>Фрагменты</th><th>Добавлен</th>
                <th><span class="sr-only">Действия</span></th></tr></thead>
              <tbody>${data.documents.map(
                (d) => html`
                <tr>
                  <td><a href=${`#/kb/doc/${d.id}`}>${d.name}</a>
                    ${demo && !d.shared ? html`<span class="badge mine">ваш</span>` : null}</td>
                  <td>${d.kind}${d.pages ? `, ${d.pages} ${d.kind === "pptx" ? "сл." : d.kind === "xlsx" ? "лист." : "стр."}` : ""}</td>
                  <td>${d.chunks}</td>
                  <td>${formatDate(d.created_at)}</td>
                  <td>${
                    d.in_folder
                      ? html`<span class="muted small">из папки</span>`
                      : d.editable
                        ? html`<button type="button" class="danger small" disabled=${removing.has(d.id)}
                        onClick=${() => remove(d)}>${removing.has(d.id) ? "Удаляю…" : "Удалить"}</button>`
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
        </section>
        <div>
        ${
          !demo
            ? html`
        <section class="panel">
          <h3>Подключённые папки</h3>
          <${FoldersPanel} />
        </section>`
            : null
        }
        ${
          showAudio
            ? html`
        <section class="panel">
          <h3>Встреча из аудиофайла</h3>
          <p class="muted small">Аудио удаляется сразу после распознавания, хранится только транскрипт.</p>
          <${AudioUpload} />
        </section>`
            : null
        }
        </div>
      </div>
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
  if (error && !data) return html`<${ErrorBox} error=${error} />`;
  if (!data) return html`<${Spinner} />`;
  return html`
    <div>
      <p><a href="#/kb">← База знаний</a></p>
      <section class="panel">
        <h2>${data.document.name}</h2>
        <ol class="chunks">${data.chunks.map(
          (c) => html`
          <li>
            <p class="muted small">${[placeLabel(data.document.kind, c.page), c.section].filter(Boolean).join(" › ")}</p>
            <p class="chunk-text">${c.text}</p>
          </li>`,
        )}</ol>
      </section>
    </div>`;
}
