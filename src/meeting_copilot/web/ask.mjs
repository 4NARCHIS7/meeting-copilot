// Question box with a streamed, verified answer, in-session Q&A history, and Quick Actions.
// Live text arrives as "delta" events and is shown greyed out (provisional); the final
// "answer" event replaces it with the server-verified text and structured citations.

import { configChanged, MAX_QUESTION_CHARS, postStream } from "./api.mjs";
import { copyText, ErrorBox, html, sourceHref } from "./ui.mjs";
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
      ? html`<button type="button" class="marker" onClick=${() => onMarker(Number(m[1]))}>
          ${part}
        </button>`
      : part;
  })}</p>`;
}

function CitationCard({ entryId, citation, active, onJump }) {
  const href = sourceHref(citation);
  const title = html`<span class="cite-title">${citation.citation}</span>`;
  return html`
    <li id=${`cite-${entryId}-${citation.number}`} class=${`cite ${active ? "active" : ""}`}>
      <span class="cite-num">[${citation.number}]</span>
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
    </li>`;
}

// Clickable example questions (public demo): answered from the server's cache, free.
function Examples({ examples, disabled, onPick }) {
  if (!examples?.length) return null;
  return html`
    <div class="examples">
      <span class="muted small">Примеры (бесплатно):</span>
      ${examples.map(
        (q) => html`
        <button type="button" class="example" disabled=${disabled} onClick=${() => onPick(q)}>
          ${q}
        </button>`,
      )}
    </div>`;
}

function UsageLine({ answer }) {
  if (!answer?.usage) return null;
  if (answer.cached) {
    return html`<p class="muted small">
      Ответ из кэша демо (${answer.provider}/${answer.model}) · для вас $0
    </p>`;
  }
  const cost =
    answer.usage.cost_usd == null ? "цена неизвестна" : `$${answer.usage.cost_usd.toFixed(5)}`;
  return html`<p class="muted small">
    ${answer.provider}/${answer.model} · ${answer.usage.input_tokens}→${answer.usage.output_tokens}
    ${" "}токенов · ${cost} · первый токен ${answer.ttft_ms ?? "—"} мс
  </p>`;
}

function HistoryEntry({ entry, active, onMarker, onJump, onCopy, copied }) {
  const { answer, sources, error, stopped, draft } = entry;
  const canCopy = Boolean(formatAnswerForCopy(entry));
  const showRefusalSources =
    (answer?.reason === "budget_exhausted" || answer?.reason === "visitor_limit") &&
    sources.length > 0;

  return html`
    <article class="ask-entry">
      <div class="ask-entry-head">
        <p class="ask-question">${entry.question}</p>
        <div class="ask-entry-actions">
          ${
            canCopy
              ? html`<button type="button" class="secondary small" onClick=${() => onCopy(entry)}>
                  ${copied ? "Скопировано" : "Копировать"}
                </button>`
              : null
          }
        </div>
      </div>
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
                  <li class="cite"><span class="cite-num">[${s.number}]</span>
                    ${sourceHref(s) ? html`<a href=${sourceHref(s)}>${s.citation}</a>` : s.citation}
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
      <${UsageLine} answer=${answer} />
    </article>`;
}

export function AskPanel({ liveSessionId, placeholder, onJump, examples }) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [draft, setDraft] = useState("");
  const [history, setHistory] = useState([]);
  const [active, setActive] = useState(null);
  const [copiedId, setCopiedId] = useState(null);
  const [copyError, setCopyError] = useState(null);
  const [quickActions, setQuickActions] = useState(() =>
    loadQuickActions(typeof localStorage !== "undefined" ? localStorage : null),
  );
  const [editingActions, setEditingActions] = useState(false);
  const [newLabel, setNewLabel] = useState("");
  const [newPrompt, setNewPrompt] = useState("");

  const abort = useRef(null);
  const stoppedRef = useRef(false);
  const mountedRef = useRef(true);
  const entryIdRef = useRef(0);

  // Leaving the page cancels an answer in flight: it would keep spending quota and budget.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abort.current?.abort();
    };
  }, []);

  function submit(event) {
    event.preventDefault();
    run(question.trim(), liveSessionId);
  }

  function pick(example) {
    setQuestion(example);
    run(example, null); // about the archive, not the live meeting: served from the cache
  }

  function triggerQuickAction(action) {
    setQuestion(action.prompt);
    run(action.prompt, liveSessionId);
  }

  function persistActions(next) {
    const storage = typeof localStorage !== "undefined" ? localStorage : null;
    setQuickActions(saveQuickActions(storage, next));
  }

  function addQuickAction() {
    const label = newLabel.trim();
    const prompt = newPrompt.trim();
    if (!label || !prompt) return;
    persistActions([...quickActions, { id: `custom_${Date.now()}`, label, prompt }]);
    setNewLabel("");
    setNewPrompt("");
  }

  function removeQuickAction(id) {
    persistActions(quickActions.filter((a) => a.id !== id));
  }

  function resetQuickActions() {
    persistActions(cloneDefaultActions());
  }

  async function run(q, sessionId) {
    if (!q || busy) return;
    abort.current?.abort();
    abort.current = new AbortController();
    stoppedRef.current = false;
    setBusy(true);
    setDraft("");
    setActive(null);
    setCopyError(null);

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
            if (mountedRef.current) setDraft(currentDraft);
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
          id: ++entryIdRef.current,
          question: q,
          answer: finalAnswer,
          sources: finalSources,
          error: finalError,
          stopped: stoppedRef.current,
          draft: currentDraft,
        };
        setHistory((prev) => [entry, ...prev]);
        setDraft("");
        setBusy(false);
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
    setHistory([]);
    setActive(null);
    setCopiedId(null);
    setCopyError(null);
  }

  return html`
    <section class="ask">
      <form onSubmit=${submit}>
        <textarea rows="2" maxlength=${MAX_QUESTION_CHARS} placeholder=${placeholder || "Спросите базу знаний…"}
          aria-label="Вопрос"
          value=${question} onInput=${(e) => setQuestion(e.currentTarget.value)}
          onKeyDown=${(e) => {
            // Enter that confirms an IME composition is not a "send".
            if (e.key === "Enter" && !e.shiftKey && !e.isComposing) submit(e);
          }}></textarea>
        <button type="submit" disabled=${busy || !question.trim()}>
          ${busy ? "Думаю…" : "Спросить"}
        </button>
        ${
          busy
            ? html`<button type="button" class="secondary" onClick=${cancel}>Отменить</button>`
            : null
        }
      </form>
      <div class="quick-actions">
        <span class="muted small">Быстрые команды:</span>
        ${quickActions.map(
          (action) => html`
          <button
            type="button"
            class="example quick-action"
            disabled=${busy}
            onClick=${() => triggerQuickAction(action)}>
            ${action.label}
          </button>`,
        )}
        <button
          type="button"
          class="link small"
          onClick=${() => setEditingActions((v) => !v)}>
          ${editingActions ? "Готово" : "Настроить быстрые команды"}
        </button>
      </div>
      ${
        editingActions
          ? html`
          <div class="quick-actions-editor">
            ${
              quickActions.length
                ? html`<ul class="quick-actions-list">${quickActions.map(
                    (a) => html`
                  <li class="quick-action-row">
                    <div>
                      <b>${a.label}</b>
                      <p class="muted small">${a.prompt}</p>
                    </div>
                    <button type="button" class="danger small"
                      onClick=${() => removeQuickAction(a.id)}>Удалить</button>
                  </li>`,
                  )}</ul>`
                : html`<p class="muted small">Список быстрых команд пуст.</p>`
            }
            <div class="quick-actions-add">
              <input type="text" placeholder="Название кнопки" aria-label="Название быстрой команды"
                value=${newLabel} onInput=${(e) => setNewLabel(e.currentTarget.value)} />
              <textarea rows="2" placeholder="Текст запроса к базе знаний"
                aria-label="Текст быстрой команды"
                value=${newPrompt} onInput=${(e) => setNewPrompt(e.currentTarget.value)}></textarea>
              <div class="quick-actions-controls">
                <button type="button" class="small"
                  disabled=${!newLabel.trim() || !newPrompt.trim()}
                  onClick=${addQuickAction}>Добавить</button>
                <button type="button" class="secondary small"
                  onClick=${resetQuickActions}>Сбросить</button>
              </div>
            </div>
          </div>`
          : null
      }
      <${Examples} examples=${examples} disabled=${busy} onPick=${pick} />
      <${ErrorBox} error=${copyError} />
      <div aria-live="polite" aria-busy=${busy ? "true" : "false"}>
        ${
          busy
            ? draft
              ? html`<p class="answer-text provisional">${draft}</p>`
              : html`<p class="muted">Ищу в базе…</p>`
            : null
        }
      </div>
      ${
        history.length
          ? html`
          <div class="ask-history">
            <div class="ask-history-head">
              <span class="muted small">История вопросов (${history.length})</span>
              <button type="button" class="link small" onClick=${clearHistory}>
                Очистить историю
              </button>
            </div>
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
          </div>`
          : null
      }
    </section>`;
}
