// A conversation with the archive: questions, streamed and then verified answers, Quick
// Actions. Live text arrives as "delta" events and is shown greyed out (provisional); the
// final "answer" event replaces it with the server-verified text and structured citations.

import { configChanged, MAX_QUESTION_CHARS, postStream } from "./api.mjs";
import { copyText, ErrorBox, html, Icon, sourceHref } from "./ui.mjs";
import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";

export const QUICK_ACTIONS_KEY = "mc_quick_actions";

export const DEFAULT_QUICK_ACTIONS = [
  {
    id: "compare_decisions",
    label: "Сверить с прошлыми решениями",
    prompt:
      "Сверь текущие договорённости и формулировки с прошлыми решениями в архиве встреч и " +
      "документах: есть ли совпадения, уточнения или противоречия? Укажи даты и источники.",
  },
  {
    id: "open_risks",
    label: "Риски и блокеры",
    prompt: "Какие открытые вопросы, блокеры и риски упоминаются в источниках?",
  },
  {
    id: "next_steps",
    label: "Итоги и шаги",
    prompt: "Кратко перечисли принятые решения и следующие шаги с ответственными.",
  },
];

function cloneDefaultActions() {
  return DEFAULT_QUICK_ACTIONS.map((a) => ({ ...a }));
}

function normalizeQuickActions(actions) {
  if (!Array.isArray(actions)) return [];
  const out = [];
  for (const [index, item] of actions.entries()) {
    if (!item || typeof item !== "object") continue;
    const label = typeof item.label === "string" ? item.label.trim() : "";
    const prompt = typeof item.prompt === "string" ? item.prompt.trim() : "";
    if (!label || !prompt) continue;
    const rawId = typeof item.id === "string" ? item.id.trim() : "";
    out.push({ id: rawId || `custom_${index + 1}`, label, prompt });
  }
  return out;
}

export function loadQuickActions(storage) {
  if (!storage || typeof storage.getItem !== "function") return cloneDefaultActions();
  try {
    const raw = storage.getItem(QUICK_ACTIONS_KEY);
    if (!raw) return cloneDefaultActions();
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return cloneDefaultActions();
    const normalized = normalizeQuickActions(parsed);
    if (parsed.length > 0 && normalized.length === 0) return cloneDefaultActions();
    return normalized;
  } catch {
    return cloneDefaultActions();
  }
}

export function saveQuickActions(storage, actions) {
  const normalized = normalizeQuickActions(actions);
  if (storage && typeof storage.setItem === "function") {
    try {
      storage.setItem(QUICK_ACTIONS_KEY, JSON.stringify(normalized));
    } catch {
      // Ignore storage quota or private-mode errors.
    }
  }
  return normalized;
}

export function formatAnswerForCopy(entry) {
  if (!entry) return "";
  const parts = [];
  if (entry.question) parts.push(`Вопрос: ${entry.question}`);
  const ans = entry.answer ?? entry;
  if (ans?.text) {
    parts.push(ans.text);
  } else if (entry.error) {
    parts.push(`Ошибка: ${entry.error}`);
  } else if (entry.stopped) {
    parts.push(entry.draft ? `${entry.draft}\n\n(Ответ отменён.)` : "Ответ отменён.");
  }
  const cites = Array.isArray(ans?.citations) ? ans.citations : [];
  if (cites.length) {
    const lines = cites.map(
      (c) => `[${c.number}] ${c.citation}${c.quote ? ` — «${c.quote}»` : ""}`,
    );
    parts.push(`Источники:\n${lines.join("\n")}`);
  }
  return parts.join("\n\n").trim();
}

// "[2]" markers become buttons that highlight the matching citation card in the same entry.
function AnswerText({ text, onMarker }) {
  const parts = text.split(/(\[\d+\])/g);
  return html`<p class="answer-text">${parts.map((part) => {
    const m = /^\[(\d+)\]$/.exec(part);
    return m
      ? html`<button type="button" class="marker" aria-label=${`Источник ${m[1]}`}
          onClick=${() => onMarker(Number(m[1]))}>${m[1]}</button>`
      : part;
  })}</p>`;
}

function CitationCard({ entryId, citation, active, onJump }) {
  const href = sourceHref(citation);
  const title = html`<span class="cite-title">${citation.citation}</span>`;
  return html`
    <li id=${`cite-${entryId}-${citation.number}`} class=${`cite ${active ? "active" : ""}`}>
      <span class="cite-num">${citation.number}</span>
      <div>
        ${
          href
            ? html`<a href=${href}>${title}</a>`
            : html`<button type="button" class="link"
            onClick=${() => onJump?.(citation.t_start)}>${title}</button>`
        }
        ${
          citation.suspicious
            ? html`<span class="badge warn" title="В источнике текст, обращённый к ИИ">
              инъекция?
            </span>`
            : null
        }
        <q class="quote">${citation.quote}</q>
      </div>
    </li>`;
}

// Clickable example questions (public demo): answered from the server's cache, free.
function Examples({ examples, disabled, onPick }) {
  if (!examples?.length) return null;
  return html`
    <div class="chips">
      <span class="muted small">Примеры, бесплатно:</span>
      ${examples.map(
        (q) => html`
        <button type="button" class="chip" disabled=${disabled} onClick=${() => onPick(q)}>
          ${q}
        </button>`,
      )}
    </div>`;
}

function usageText(answer) {
  if (!answer?.usage) return "";
  if (answer.cached) {
    return `Ответ из кэша демо (${answer.provider}/${answer.model}) · для вас $0`;
  }
  const cost =
    answer.usage.cost_usd == null ? "цена неизвестна" : `$${answer.usage.cost_usd.toFixed(5)}`;
  const tokens = `${answer.usage.input_tokens}→${answer.usage.output_tokens} токенов`;
  const first = `первый токен ${answer.ttft_ms ?? "—"} мс`;
  return `${answer.provider}/${answer.model} · ${tokens} · ${cost} · ${first}`;
}

function HistoryEntry({ entry, active, onMarker, onJump, onCopy, copied }) {
  const { answer, sources, error, stopped, draft } = entry;
  const canCopy = Boolean(formatAnswerForCopy(entry));
  const showRefusalSources =
    (answer?.reason === "budget_exhausted" || answer?.reason === "visitor_limit") &&
    sources.length > 0;

  return html`
    <article class="turn" id=${`turn-${entry.id}`}>
      <p class="question">${entry.question}</p>
      <${ErrorBox} error=${error} />
      ${
        stopped && !answer
          ? html`${draft ? html`<p class="answer-text provisional">${draft}</p>` : null}
              <p class="muted">Ответ отменён.</p>`
          : null
      }
      ${
        answer?.refused
          ? html`
            <div class="refusal">${answer.text}</div>
            ${
              showRefusalSources
                ? html`<ul class="cites">${sources.map(
                    (s) => html`
                  <li class="cite"><span class="cite-num">${s.number}</span>
                    <div>${
                      sourceHref(s)
                        ? html`<a class="cite-title" href=${sourceHref(s)}>${s.citation}</a>`
                        : s.citation
                    }</div>
                  </li>`,
                  )}</ul>`
                : null
            }`
          : null
      }
      ${
        answer && !answer.refused
          ? html`
            <${AnswerText} text=${answer.text} onMarker=${(n) => onMarker(entry.id, n)} />
            <ul class="cites">${answer.citations.map(
              (c) => html`
              <${CitationCard}
                key=${c.number}
                entryId=${entry.id}
                citation=${c}
                active=${active?.entryId === entry.id && active?.number === c.number}
                onJump=${onJump} />`,
            )}</ul>`
          : null
      }
      ${
        answer?.warnings?.length
          ? html`<ul class="warnings">${answer.warnings.map((w) => html`<li>${w}</li>`)}</ul>`
          : null
      }
      <footer class="turn-foot">
        ${
          canCopy
            ? html`<button type="button" class="ghost small" onClick=${() => onCopy(entry)}>
                <${Icon} name=${copied ? "check" : "copy"} />
                ${copied ? "Скопировано" : "Копировать"}
              </button>`
            : null
        }
        <span class="muted small">${usageText(answer)}</span>
      </footer>
    </article>`;
}

function QuickActionsEditor({ actions, onChange, onReset }) {
  const [label, setLabel] = useState("");
  const [prompt, setPrompt] = useState("");

  function add() {
    if (!label.trim() || !prompt.trim()) return;
    onChange([...actions, { id: `custom_${Date.now()}`, label, prompt }]);
    setLabel("");
    setPrompt("");
  }

  return html`
    <div class="card quick-editor">
      ${
        actions.length
          ? html`<ul>${actions.map(
              (a) => html`
            <li>
              <div><b>${a.label}</b><p class="muted small">${a.prompt}</p></div>
              <button type="button" class="icon-button" title="Удалить"
                aria-label=${`Удалить быструю команду «${a.label}»`}
                onClick=${() => onChange(actions.filter((x) => x.id !== a.id))}>
                <${Icon} name="trash" /></button>
            </li>`,
            )}</ul>`
          : html`<p class="muted small">Список быстрых команд пуст.</p>`
      }
      <input type="text" placeholder="Название кнопки" aria-label="Название быстрой команды"
        value=${label} onInput=${(e) => setLabel(e.currentTarget.value)} />
      <textarea rows="2" placeholder="Текст запроса к базе знаний"
        aria-label="Текст быстрой команды"
        value=${prompt} onInput=${(e) => setPrompt(e.currentTarget.value)}></textarea>
      <div class="actions">
        <button type="button" class="small" disabled=${!label.trim() || !prompt.trim()}
          onClick=${add}>Добавить</button>
        <button type="button" class="secondary small" onClick=${onReset}>Сбросить</button>
      </div>
    </div>`;
}

// Conversations outlive the page they are on: going to a source and back keeps them. In
// memory only, one per live session and one for the archive.
const threads = new Map();
const BASE_THREAD = "base";
const THREAD_LIMIT = 50;
let lastEntryId = 0;

const NEAR_END_PX = 80;

// `children`: what stands in place of the conversation while `showThread` is off (the live
// page shows the summary there). `onAsk` is called when a question goes out.
export function AskPanel({
  liveSessionId,
  placeholder,
  onJump,
  examples,
  title,
  onAsk,
  showThread = true,
  children,
}) {
  const threadKey = liveSessionId || BASE_THREAD;
  const [, redraw] = useState(0);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(null); // {key, question, draft} while an answer comes
  const [active, setActive] = useState(null);
  const [copiedId, setCopiedId] = useState(null);
  const [copyError, setCopyError] = useState(null);
  const [quickActions, setQuickActions] = useState(() =>
    loadQuickActions(typeof localStorage !== "undefined" ? localStorage : null),
  );
  const [editingActions, setEditingActions] = useState(false);

  const history = threads.get(threadKey) || [];
  const busy = pending != null;
  const abort = useRef(null);
  const stoppedRef = useRef(false);
  const mountedRef = useRef(true);
  const root = useRef(null);
  const box = useRef(null);
  const follow = useRef(true); // the reader is at the end: new text keeps it in view

  // Leaving the page cancels an answer in flight: it would keep spending quota and budget.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abort.current?.abort();
    };
  }, []);

  // The page that is a question starts in its field. Not on a phone: the keyboard would cover
  // the page before anyone asked for it.
  useEffect(() => {
    if (title && matchMedia("(pointer: fine)").matches) box.current.focus({ preventScroll: true });
  }, []);

  const scroller = () => root.current?.closest("[data-scroll]") || root.current;

  useEffect(() => {
    const area = scroller();
    const onScroll = () => {
      follow.current = area.scrollHeight - area.scrollTop - area.clientHeight < NEAR_END_PX;
    };
    area.addEventListener("scroll", onScroll, { passive: true });
    return () => area.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (!pending || !follow.current || !showThread) return;
    const area = scroller();
    area.scrollTop = area.scrollHeight;
  }, [pending, showThread]);

  // The box grows with the text, up to the height the stylesheet allows.
  useEffect(() => {
    const el = box.current;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [question]);

  function submit(event) {
    event.preventDefault();
    run(question.trim(), liveSessionId);
  }

  function setActions(next) {
    const storage = typeof localStorage !== "undefined" ? localStorage : null;
    setQuickActions(saveQuickActions(storage, next));
  }

  async function run(q, sessionId) {
    if (!q || busy) return;
    const key = threadKey;
    abort.current?.abort();
    abort.current = new AbortController();
    stoppedRef.current = false;
    follow.current = true;
    setPending({ question: q, draft: "" });
    setQuestion("");
    setActive(null);
    setCopyError(null);
    onAsk?.();

    let cached = false;
    let finalAnswer = null;
    let finalSources = [];
    let finalError = null;
    let currentDraft = "";

    try {
      await postStream(
        "/api/ask",
        { question: q, live_session_id: sessionId || null },
        (type, data) => {
          if (type === "sources") {
            finalSources = data.sources || [];
          } else if (type === "delta") {
            currentDraft += data.text || "";
            if (mountedRef.current) setPending({ question: q, draft: currentDraft });
          } else if (type === "answer") {
            finalAnswer = data;
            cached = Boolean(data.cached);
          } else if (type === "error") {
            finalError = data.message;
          }
        },
        abort.current.signal,
      );
    } catch (exc) {
      if (exc.name !== "AbortError") finalError = exc.message || String(exc);
    } finally {
      if (mountedRef.current) {
        const entry = {
          id: ++lastEntryId,
          question: q,
          answer: finalAnswer,
          sources: finalSources,
          error: finalError,
          stopped: stoppedRef.current,
          draft: currentDraft,
        };
        threads.set(key, [...(threads.get(key) || []), entry].slice(-THREAD_LIMIT));
        setPending(null);
        // What did not get an answer can be asked again without typing it.
        if (!finalAnswer) setQuestion((now) => now || q);
        if (follow.current) {
          requestAnimationFrame(() =>
            document.getElementById(`turn-${entry.id}`)?.scrollIntoView({ block: "start" }),
          );
        }
      }
      if (!cached) configChanged(); // quota and budget may have moved, a cancelled answer too
    }
  }

  // Closing the stream makes the server close the model's: the rest of the answer is not paid.
  function cancel() {
    stoppedRef.current = true;
    abort.current?.abort();
  }

  function highlight(entryId, number) {
    setActive({ entryId, number });
    if (typeof document !== "undefined") {
      document.getElementById(`cite-${entryId}-${number}`)?.scrollIntoView({ block: "nearest" });
    }
  }

  async function copyEntry(entry) {
    setCopyError(null);
    try {
      await copyText(formatAnswerForCopy(entry));
      setCopiedId(entry.id);
    } catch (exc) {
      setCopyError(exc);
    }
  }

  function clearHistory() {
    threads.delete(threadKey);
    setActive(null);
    setCopiedId(null);
    setCopyError(null);
    redraw((n) => n + 1);
  }

  const empty = !history.length && !busy;
  return html`
    <section class=${`ask ${empty ? "ask-empty" : ""}`} ref=${root}>
      ${
        showThread
          ? html`
        <div class="thread">
          ${empty && title ? html`<h1 class="hello">${title}</h1>` : null}
          ${history.map(
            (entry) => html`
            <${HistoryEntry}
              key=${entry.id}
              entry=${entry}
              active=${active}
              onMarker=${highlight}
              onJump=${onJump}
              onCopy=${copyEntry}
              copied=${copiedId === entry.id} />`,
          )}
          <div aria-live="polite" aria-busy=${busy ? "true" : "false"}>
            ${
              busy
                ? html`<article class="turn">
                  <p class="question">${pending.question}</p>
                  ${
                    pending.draft
                      ? html`<p class="answer-text provisional">${pending.draft}</p>`
                      : html`<p class="thinking">Ищу в базе…</p>`
                  }
                </article>`
                : null
            }
          </div>
          <${ErrorBox} error=${copyError} />
        </div>`
          : html`<div class="thread">${children}</div>`
      }
      <div class="composer-dock">
        <form class="composer" onSubmit=${submit}>
          <textarea rows="1" ref=${box} maxlength=${MAX_QUESTION_CHARS}
            placeholder=${placeholder || "Спросите о встречах и документах"}
            aria-label="Вопрос"
            value=${question} onInput=${(e) => setQuestion(e.currentTarget.value)}
            onKeyDown=${(e) => {
              // Enter that confirms an IME composition is not a "send".
              if (e.key === "Enter" && !e.shiftKey && !e.isComposing) submit(e);
            }}></textarea>
          ${
            busy
              ? html`<button type="button" class="send" title="Отменить" aria-label="Отменить"
                  onClick=${cancel}><i class="stop" aria-hidden="true"></i></button>`
              : html`<button type="submit" class="send" title="Спросить" aria-label="Спросить"
                  disabled=${!question.trim()}><${Icon} name="send" /></button>`
          }
        </form>
        <div class="chips">
          ${quickActions.map(
            (action) => html`
            <button type="button" class="chip" disabled=${busy} title=${action.prompt}
              onClick=${() => run(action.prompt, liveSessionId)}>${action.label}</button>`,
          )}
          <button type="button" class="icon-button" title="Настроить быстрые команды"
            aria-label="Настроить быстрые команды" aria-expanded=${editingActions ? "true" : "false"}
            onClick=${() => setEditingActions((v) => !v)}>
            <${Icon} name=${editingActions ? "close" : "tune"} /></button>
          ${
            history.length && showThread
              ? html`<button type="button" class="ghost small clear" onClick=${clearHistory}>
                  Очистить историю</button>`
              : null
          }
        </div>
        ${
          editingActions
            ? html`<${QuickActionsEditor} actions=${quickActions} onChange=${setActions}
                onReset=${() => setActions(cloneDefaultActions())} />`
            : null
        }
        ${
          empty
            ? html`<${Examples} examples=${examples} disabled=${busy}
                onPick=${(q) => run(q, null) /* about the archive, not the live meeting: cached */} />`
            : null
        }
      </div>
    </section>`;
}
