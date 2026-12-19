// Question box with a streamed, verified answer.
// Live text arrives as "delta" events and is shown greyed out (provisional); the final
// "answer" event replaces it with the server-verified text and structured citations.

import { configChanged, MAX_QUESTION_CHARS, postStream } from "./api.mjs";
import { ErrorBox, html, sourceHref } from "./ui.mjs";
import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";

// "[2]" markers become buttons that highlight the matching citation card.
function AnswerText({ text, onMarker }) {
  const parts = text.split(/(\[\d+\])/g);
  return html`<p class="answer-text">${parts.map((part) => {
    const m = /^\[(\d+)\]$/.exec(part);
    return m
      ? html`<button type="button" class="marker" onClick=${() => onMarker(Number(m[1]))}>${part}</button>`
      : part;
  })}</p>`;
}

function CitationCard({ citation, active, onJump }) {
  const href = sourceHref(citation);
  const title = html`<span class="cite-title">${citation.citation}</span>`;
  return html`
    <li id=${`cite-${citation.number}`} class=${`cite ${active ? "active" : ""}`}>
      <span class="cite-num">[${citation.number}]</span>
      ${
        href
          ? html`<a href=${href}>${title}</a>`
          : html`<button type="button" class="link" onClick=${() => onJump?.(citation.t_start)}>${title}</button>`
      }
      ${citation.suspicious ? html`<span class="badge warn" title="В источнике текст, обращённый к ИИ">инъекция?</span>` : null}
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
        <button type="button" class="example" disabled=${disabled} onClick=${() => onPick(q)}>${q}</button>`,
      )}
    </div>`;
}

export function AskPanel({ liveSessionId, placeholder, onJump, examples }) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [draft, setDraft] = useState("");
  const [answer, setAnswer] = useState(null);
  const [sources, setSources] = useState([]);
  const [error, setError] = useState(null);
  const [active, setActive] = useState(null);
  const [stopped, setStopped] = useState(false); // the person cancelled the answer
  const abort = useRef(null);
  // Leaving the page cancels an answer in flight: it would keep spending quota and budget.
  useEffect(() => () => abort.current?.abort(), []);

  function submit(event) {
    event.preventDefault();
    run(question.trim(), liveSessionId);
  }

  function pick(example) {
    setQuestion(example);
    run(example, null); // about the archive, not the live meeting: served from the cache
  }

  async function run(q, sessionId) {
    if (!q || busy) return;
    abort.current?.abort();
    abort.current = new AbortController();
    setBusy(true);
    setDraft("");
    setAnswer(null);
    setSources([]);
    setError(null);
    setActive(null);
    setStopped(false);
    let cached = false;
    try {
      await postStream(
        "/api/ask",
        { question: q, live_session_id: sessionId || null },
        (type, data) => {
          if (type === "sources") setSources(data.sources);
          else if (type === "delta") setDraft((d) => d + data.text);
          else if (type === "answer") {
            setAnswer(data);
            cached = !!data.cached;
          } else if (type === "error") setError(new Error(data.message));
        },
        abort.current.signal,
      );
    } catch (exc) {
      if (exc.name !== "AbortError") setError(exc);
    } finally {
      setBusy(false);
      if (!cached) configChanged(); // quota and budget may have moved, a cancelled answer too
    }
  }

  // Closing the stream makes the server close the model's: the rest of the answer is not paid.
  function cancel() {
    abort.current?.abort();
    setStopped(true);
  }

  function highlight(number) {
    setActive(number);
    document.getElementById(`cite-${number}`)?.scrollIntoView({ block: "nearest" });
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
        <button type="submit" disabled=${busy || !question.trim()}>${busy ? "Думаю…" : "Спросить"}</button>
        ${busy ? html`<button type="button" class="secondary" onClick=${cancel}>Отменить</button>` : null}
      </form>
      <${Examples} examples=${examples} disabled=${busy} onPick=${pick} />
      <${ErrorBox} error=${error} />
      <div aria-live="polite" aria-busy=${busy ? "true" : "false"}>
      ${busy && !answer && draft ? html`<p class="answer-text provisional">${draft}</p>` : null}
      ${busy && !answer && !draft ? html`<p class="muted">Ищу в базе…</p>` : null}
      ${stopped && !busy && !answer ? html`<p class="muted">Ответ отменён.</p>` : null}
      ${
        answer?.refused
          ? html`
        <div class="refusal">${answer.text}</div>
        ${
          (answer.reason === "budget_exhausted" || answer.reason === "visitor_limit") &&
          sources.length
            ? html`
          <ul class="cites">${sources.map(
            (s) => html`
            <li class="cite"><span class="cite-num">[${s.number}]</span>
              ${sourceHref(s) ? html`<a href=${sourceHref(s)}>${s.citation}</a>` : s.citation}</li>`,
          )}
          </ul>`
            : null
        }`
          : null
      }
      ${
        answer && !answer.refused
          ? html`
        <${AnswerText} text=${answer.text} onMarker=${highlight} />
        <ul class="cites">${answer.citations.map(
          (c) => html`
          <${CitationCard} citation=${c} active=${active === c.number} onJump=${onJump} />`,
        )}</ul>`
          : null
      }
      ${
        answer?.warnings?.length
          ? html`
        <ul class="warnings">${answer.warnings.map((w) => html`<li>${w}</li>`)}</ul>`
          : null
      }
      ${
        answer?.usage && answer.cached
          ? html`
        <p class="muted small">Ответ из кэша демо (${answer.provider}/${answer.model}) · для вас $0</p>`
          : null
      }
      ${
        answer?.usage && !answer.cached
          ? html`
        <p class="muted small">${answer.provider}/${answer.model} ·
          ${answer.usage.input_tokens}→${answer.usage.output_tokens} токенов ·
          ${answer.usage.cost_usd == null ? "цена неизвестна" : `$${answer.usage.cost_usd.toFixed(5)}`} ·
          первый токен ${answer.ttft_ms ?? "—"} мс</p>`
          : null
      }
      </div>
    </section>`;
}
