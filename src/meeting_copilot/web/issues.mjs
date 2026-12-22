// Post-call HITL agent UI: review, edit, confirm, and roll back GitHub Issue drafts.

import { getJSON, MAX_ISSUE_TITLE_CHARS, MAX_REASON_CHARS, send } from "./api.mjs";
import { Empty, ErrorBox, html, Spinner, useReconnects } from "./ui.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";

export const ISSUE_STATUS_LABELS = Object.freeze({
  draft: "Черновик",
  creating: "Создаётся…",
  created: "Создана",
  rolled_back: "Отозвана",
  failed: "Ошибка",
});

export function formatIssueStatus(status) {
  return ISSUE_STATUS_LABELS[status] || String(status || "—");
}

export function isEditableStatus(status) {
  return status === "draft" || status === "failed";
}

export function isSafeIssueUrl(url) {
  if (typeof url !== "string" || !url.trim()) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

export function parseLabelsInput(raw) {
  if (typeof raw !== "string") return [];
  const seen = new Set();
  const out = [];
  for (const part of raw.split(",")) {
    const cleaned = part.trim();
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      out.push(cleaned);
    }
  }
  return out;
}

export function formatLabelsInput(labels) {
  if (!Array.isArray(labels)) return "";
  return labels
    .map((item) => String(item).trim())
    .filter(Boolean)
    .join(", ");
}

// Why «Подготовить черновики» made fewer drafts than the summary has tasks.
export function skippedNote(count) {
  return (
    `Пропущено задач: ${count}. Их цитат нет в расшифровке.` +
    " Пересоздайте саммари и подготовьте черновики ещё раз."
  );
}

export function noDraftsNote(hasSummary, prepared) {
  if (!hasSummary) return "Сначала создайте саммари встречи, чтобы извлечь задачи.";
  if (prepared) return "В саммари этой встречи нет задач.";
  return "Черновиков пока нет. Нажмите «Подготовить черновики».";
}

function statusBadgeClass(status) {
  if (status === "failed") return "badge warn";
  if (status === "created") return "badge mine";
  return "badge";
}

function toDraftForm(issue, defaultRepo) {
  return {
    title: issue.title || "",
    repo: issue.repo || defaultRepo || "",
    labelsText: formatLabelsInput(issue.labels),
    body: issue.body || "",
  };
}

function isDirty(form, issue, defaultRepo) {
  const base = toDraftForm(issue, defaultRepo);
  return (
    form.title !== base.title ||
    form.repo !== base.repo ||
    form.labelsText !== base.labelsText ||
    form.body !== base.body
  );
}

function IssueCard({ issue, defaultRepo, githubConfigured, onUpdated, onFailed }) {
  const [form, setForm] = useState(() => toDraftForm(issue, defaultRepo));
  const [busy, setBusy] = useState("");
  const [confirmMode, setConfirmMode] = useState("");
  const [rollbackReason, setRollbackReason] = useState("");
  const [error, setError] = useState(null);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    setForm(toDraftForm(issue, defaultRepo));
    setConfirmMode("");
  }, [issue.id, issue.title, issue.repo, issue.body, issue.status, issue.updated_at, defaultRepo]);

  const editable = isEditableStatus(issue.status);
  const safeUrl = isSafeIssueUrl(issue.issue_url) ? issue.issue_url : null;

  // A failed attempt changes the card on the server too (its status, the reason): show that.
  // The card then says why itself; other errors are said below it.
  async function fail(exc) {
    const fresh = await onFailed(issue.id);
    if (!fresh?.error_message || !exc.message.includes(fresh.error_message)) setError(exc);
  }

  async function saveDraft() {
    setBusy("save");
    setError(null);
    setNotice("");
    try {
      const payload = {
        title: form.title,
        repo: form.repo,
        labels: parseLabelsInput(form.labelsText),
        body: form.body,
      };
      const res = await send("PATCH", `/api/issues/${issue.id}`, payload);
      onUpdated(res.issue);
      setNotice("Черновик сохранён.");
      return res.issue;
    } catch (exc) {
      setError(exc);
      return null;
    } finally {
      setBusy("");
    }
  }

  async function confirmCreate() {
    setBusy("confirm");
    setError(null);
    setNotice("");
    try {
      if (isDirty(form, issue, defaultRepo)) {
        const saved = await send("PATCH", `/api/issues/${issue.id}`, {
          title: form.title,
          repo: form.repo,
          labels: parseLabelsInput(form.labelsText),
          body: form.body,
        });
        onUpdated(saved.issue);
      }
      const res = await send("POST", `/api/issues/${issue.id}/confirm`, { confirm: true });
      onUpdated(res.issue);
      setConfirmMode("");
      setNotice(
        res.already_created
          ? `Issue #${res.issue.issue_number} уже была создана ранее.`
          : `Создана GitHub Issue #${res.issue.issue_number}.`,
      );
    } catch (exc) {
      await fail(exc);
    } finally {
      setBusy("");
    }
  }

  async function confirmRollback() {
    setBusy("rollback");
    setError(null);
    setNotice("");
    try {
      const res = await send("POST", `/api/issues/${issue.id}/rollback`, {
        confirm: true,
        reason: rollbackReason,
      });
      onUpdated(res.issue);
      setConfirmMode("");
      setRollbackReason("");
      setNotice(
        res.already_rolled_back
          ? "Задача уже была отозвана ранее."
          : `GitHub Issue #${res.issue.issue_number} закрыта.`,
      );
    } catch (exc) {
      await fail(exc);
    } finally {
      setBusy("");
    }
  }

  return html`
    <article class="card issue">
      <div class="folder-head">
        <strong>Задача #${issue.item_index + 1}</strong>
        <span class=${statusBadgeClass(issue.status)}>${formatIssueStatus(issue.status)}</span>
      </div>
      ${
        issue.issue_number != null
          ? html`
        <p class="small">
          GitHub Issue:${" "}
          ${
            safeUrl
              ? html`<a href=${safeUrl} target="_blank" rel="noopener noreferrer">
                #${issue.issue_number}
              </a>`
              : html`<span>#${issue.issue_number}</span>`
          }
          ${issue.repo ? ` · ${issue.repo}` : ""}
        </p>`
          : null
      }
      ${
        editable
          ? html`
        <div class="form">
          <label>
            Заголовок
            <input type="text" maxlength=${MAX_ISSUE_TITLE_CHARS} value=${form.title}
              disabled=${!!busy}
              onInput=${(e) => setForm((f) => ({ ...f, title: e.target.value }))} />
          </label>
          <label>
            Репозиторий (owner/repo)
            <input type="text" placeholder="owner/repo" value=${form.repo}
              disabled=${!!busy}
              onInput=${(e) => setForm((f) => ({ ...f, repo: e.target.value }))} />
          </label>
          <label>
            Метки (через запятую)
            <input type="text" placeholder="meeting-action" value=${form.labelsText}
              disabled=${!!busy}
              onInput=${(e) => setForm((f) => ({ ...f, labelsText: e.target.value }))} />
          </label>
          <label>
            Описание (Markdown)
            <textarea rows="5" value=${form.body} disabled=${!!busy}
              onInput=${(e) => setForm((f) => ({ ...f, body: e.target.value }))}></textarea>
          </label>
          <div class="actions">
            <button type="button" class="secondary" disabled=${!!busy} onClick=${saveDraft}>
              ${busy === "save" ? "Сохраняю…" : "Сохранить"}
            </button>
            <button type="button" disabled=${!!busy || !githubConfigured}
              onClick=${() => setConfirmMode("create")}>
              Подтвердить и создать Issue
            </button>
          </div>
          ${
            confirmMode === "create"
              ? html`
            <div class="notice">
              <p>Создать GitHub Issue в репозитории <b>${form.repo || "(не указан)"}</b>?</p>
              <div class="actions">
                <button type="button" disabled=${!!busy} onClick=${confirmCreate}>
                  ${busy === "confirm" ? "Создаю…" : "Да, создать Issue"}
                </button>
                <button type="button" class="secondary" disabled=${!!busy}
                  onClick=${() => setConfirmMode("")}>Отмена</button>
              </div>
            </div>`
              : null
          }
        </div>`
          : html`
        <div>
          <p><b>${issue.title}</b></p>
          ${
            Array.isArray(issue.labels) && issue.labels.length
              ? html`
            <p class="small muted">Метки: ${formatLabelsInput(issue.labels)}</p>`
              : null
          }
          <pre class="chunk-text small">${issue.body}</pre>
          ${
            issue.status === "created"
              ? html`
            <div class="actions">
              <button type="button" class="danger" disabled=${!!busy}
                onClick=${() => setConfirmMode("rollback")}>
                Отозвать (закрыть Issue)
              </button>
            </div>
            ${
              confirmMode === "rollback"
                ? html`
              <div class="notice">
                <p>Закрыть GitHub Issue #${issue.issue_number} со статусом «not planned»?</p>
                <label>
                  Причина отзыва (необязательно)
                  <input type="text" maxlength=${MAX_REASON_CHARS} value=${rollbackReason}
                    disabled=${!!busy}
                    onInput=${(e) => setRollbackReason(e.target.value)} />
                </label>
                <div class="actions">
                  <button type="button" class="danger" disabled=${!!busy}
                    onClick=${confirmRollback}>
                    ${busy === "rollback" ? "Закрываю…" : "Подтвердить отзыв"}
                  </button>
                  <button type="button" class="secondary" disabled=${!!busy}
                    onClick=${() => setConfirmMode("")}>Отмена</button>
                </div>
              </div>`
                : null
            }`
              : issue.status === "creating"
                ? html`
            <p class="small muted">Если статус не меняется дольше двух минут, ответ GitHub
              потерялся. Повторите: сначала проверю, не создана ли Issue, второй не будет.</p>
            <div class="actions">
              <button type="button" class="secondary" disabled=${!!busy} onClick=${confirmCreate}>
                ${busy === "confirm" ? "Проверяю…" : "Повторить"}
              </button>
            </div>`
                : null
          }
        </div>`
      }
      ${issue.error_message ? html`<p class="error">${issue.error_message}</p>` : null}
      <${ErrorBox} error=${error} />
      ${notice ? html`<p class="ok small">${notice}</p>` : null}
    </article>`;
}

export function IssuesPanel({ meetingId, summary }) {
  const [state, setState] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState("");
  const [prepared, setPrepared] = useState(null); // the last «Подготовить черновики»: {skipped}
  const reconnects = useReconnects();

  useEffect(() => {
    let active = true;
    getJSON(`/api/meetings/${meetingId}/issues`)
      .then((res) => {
        if (!active) return;
        setState(res);
        setError(null);
      })
      .catch((exc) => {
        if (!active) return;
        setError(exc);
      });
    return () => {
      active = false;
    };
  }, [meetingId, reconnects]);
  useEffect(() => setPrepared(null), [meetingId, summary]); // it was about the old summary

  async function prepareDrafts() {
    setBusy("draft");
    setError(null);
    try {
      const res = await send("POST", `/api/meetings/${meetingId}/issues/drafts`);
      setState((prev) => ({
        issues: res.issues,
        github_configured: prev ? prev.github_configured : false,
        default_repo: prev ? prev.default_repo : null,
      }));
      setPrepared({ skipped: res.skipped });
    } catch (exc) {
      setError(exc);
    } finally {
      setBusy("");
    }
  }

  function replaceIssue(updated) {
    setState((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        issues: prev.issues.map((item) => (item.id === updated.id ? updated : item)),
      };
    });
  }

  // The issue as the server has it now, also put on the page; undefined when it cannot say.
  async function refreshIssue(id) {
    try {
      const { issues } = await getJSON(`/api/meetings/${meetingId}/issues`);
      const fresh = issues.find((item) => item.id === id);
      if (fresh) replaceIssue(fresh);
      return fresh;
    } catch {
      return undefined;
    }
  }

  return html`
    <section class="issues">
      <p class="muted">Черновики собираются из задач саммари. В GitHub ничего не уходит,
        пока вы не подтвердите каждую.</p>
      <button type="button" disabled=${!summary || !!busy} onClick=${prepareDrafts}>
        ${busy === "draft" ? "Готовлю…" : "Подготовить черновики"}
      </button>
      ${
        state && !state.github_configured
          ? html`
        <p class="notice">
          Токен GitHub не настроен (MC_GITHUB_TOKEN): можно редактировать черновики,
          но отправка в GitHub отключена.
        </p>`
          : null
      }
      <${ErrorBox} error=${error} />
      ${prepared?.skipped ? html`<p class="notice">${skippedNote(prepared.skipped)}</p>` : null}
      ${!state && !error ? html`<${Spinner} />` : null}
      ${
        state && !state.issues.length && !prepared?.skipped
          ? html`<${Empty}>${noDraftsNote(!!summary, !!prepared)}</${Empty}>`
          : null
      }
      ${
        state?.issues.length
          ? html`
        <div class="issue-list">
          ${state.issues.map(
            (issue) => html`
            <${IssueCard} key=${issue.id} issue=${issue}
              defaultRepo=${state.default_repo}
              githubConfigured=${state.github_configured}
              onUpdated=${replaceIssue} onFailed=${refreshIssue} />`,
          )}
        </div>`
          : null
      }
    </section>`;
}
