// Question box with a streamed, verified answer.
// Live text arrives as "delta" events and is shown greyed out (provisional); the final
// "answer" event replaces it with the server-verified text and structured citations.

import { useRef, useState } from "./vendor/preact-hooks.mjs";
import { postStream } from "./api.mjs";
import { ErrorBox, html, sourceHref } from "./ui.mjs";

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
      ${href
        ? html`<a href=${href}>${title}</a>`
        : html`<button type="button" class="link" onClick=${() => onJump && onJump(citation.t_start)}>${title}</button>`}
      ${citation.suspicious ? html`<span class="badge warn" title="В источнике текст, обращённый к ИИ">инъекция?</span>` : null}
      <q class="quote">${citation.quote}</q>
    </li>`;
}

export function AskPanel({ liveSessionId, placeholder, onJump }) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [draft, setDraft] = useState("");
  const [answer, setAnswer] = useState(null);
  const [sources, setSources] = useState([]);
  const [error, setError] = useState(null);
  const [active, setActive] = useState(null);
  const abort = useRef(null);

  async function submit(event) {
    event.preventDefault();
    const q = question.trim();
    if (!q || busy) return;
    abort.current?.abort();
    abort.current = new AbortController();
    setBusy(true);
    setDraft("");
    setAnswer(null);
    setSources([]);
    setError(null);
    setActive(null);
    try {
      await postStream(
        "/api/ask",
        { question: q, live_session_id: liveSessionId || null },
        (type, data) => {
          if (type === "sources") setSources(data.sources);
          else if (type === "delta") setDraft((d) => d + data.text);
          else if (type === "answer") setAnswer(data);
          else if (type === "error") setError(new Error(data.message));
        },
        abort.current.signal,
      );
    } catch (exc) {
      if (exc.name !== "AbortError") setError(exc);
    } finally {
      setBusy(false);
    }
  }

  function highlight(number) {
    setActive(number);
    document.getElementById(`cite-${number}`)?.scrollIntoView({ block: "nearest" });
  }

  return html`
    <section class="ask">
      <form onSubmit=${submit}>
        <textarea rows="2" maxlength="1000" placeholder=${placeholder || "Спросите базу знаний…"}
          value=${question} onInput=${(e) => setQuestion(e.currentTarget.value)}
          onKeyDown=${(e) => { if (e.key === "Enter" && !e.shiftKey) submit(e); }}></textarea>
        <button type="submit" disabled=${busy || !question.trim()}>${busy ? "Думаю…" : "Спросить"}</button>
      </form>
      <${ErrorBox} error=${error} />
      ${busy && !answer && draft ? html`<p class="answer-text provisional">${draft}</p>` : null}
      ${busy && !answer && !draft ? html`<p class="muted">Ищу в базе…</p>` : null}
      ${answer && answer.refused ? html`
        <div class="refusal">${answer.text}</div>
        ${answer.reason === "budget_exhausted" && sources.length ? html`
          <ul class="cites">${sources.map((s) => html`
            <li class="cite"><span class="cite-num">[${s.number}]</span>
              ${sourceHref(s) ? html`<a href=${sourceHref(s)}>${s.citation}</a>` : s.citation}</li>`)}
          </ul>` : null}` : null}
      ${answer && !answer.refused ? html`
        <${AnswerText} text=${answer.text} onMarker=${highlight} />
        <ul class="cites">${answer.citations.map((c) => html`
          <${CitationCard} citation=${c} active=${active === c.number} onJump=${onJump} />`)}</ul>` : null}
      ${answer && answer.warnings && answer.warnings.length ? html`
        <ul class="warnings">${answer.warnings.map((w) => html`<li>${w}</li>`)}</ul>` : null}
      ${answer && answer.usage ? html`
        <p class="muted small">${answer.provider}/${answer.model} ·
          ${answer.usage.input_tokens}→${answer.usage.output_tokens} токенов ·
          ${answer.usage.cost_usd == null ? "цена неизвестна" : `$${answer.usage.cost_usd.toFixed(5)}`} ·
          первый токен ${answer.ttft_ms ?? "—"} мс</p>` : null}
    </section>`;
}
