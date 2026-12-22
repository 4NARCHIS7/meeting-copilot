// Live screen: transcript as it is spoken, rolling summary and questions about the meeting.
// Fed by a live session over Server-Sent Events (docs/live-protocol.md): a replay of a
// stored meeting, or a call recorded by the Mac agent. A call opens here by itself.

import { formatTime, send } from "./api.mjs";
import { AskPanel } from "./ask.mjs";
import { reloadMeetings, useMeetings } from "./meetings.mjs";
import {
  Empty,
  ErrorBox,
  html,
  SegmentLine,
  SummaryView,
  Switch,
  showInList,
  TapePanel,
  voiceKey,
  voicesOf,
} from "./ui.mjs";
import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";

const SPEEDS = [1, 5, 20];

// A segment event: the same id replaces the earlier version (draft -> final); a final with
// no text takes the line back (an echo, or a draft that came out empty). Two channels may
// finish out of order, so lines are kept in the order they were spoken.
// One malformed event must not break the handler; it is skipped.
function parseEvent(e) {
  try {
    return JSON.parse(e.data);
  } catch {
    console.warn("live: skipped an event that is not JSON:", e.type);
    return null;
  }
}

export function applySegment(all, seg) {
  const rest = all.filter((s) => s.id !== seg.id);
  if (seg.final && !seg.text) return rest;
  const at = rest.findIndex((s) => s.t_start > seg.t_start);
  return at < 0 ? [...rest, seg] : [...rest.slice(0, at), seg, ...rest.slice(at)];
}

const forgetSession = () => sessionStorage.removeItem("liveSession");

// Nothing is on: how a call gets here, and a stored meeting to play instead.
function StartReplay({ demo, onStart, error }) {
  const { meetings, error: listError } = useMeetings();
  const [meetingId, setMeetingId] = useState("");
  const [speed, setSpeed] = useState(5);
  const [summarize, setSummarize] = useState(true);
  const [starting, setStarting] = useState(false); // a replay request is on its way
  const chosen = meetingId || (meetings?.length ? String(meetings[0].id) : "");

  async function submit(event) {
    event.preventDefault();
    if (starting || !chosen) return; // a double click must not start two replays
    setStarting(true);
    await onStart({ meeting_id: Number(chosen), speed, summarize });
    setStarting(false);
  }

  return html`
    <div class="page narrow">
      <h1>Звонка сейчас нет</h1>
      <p class="lead">${
        demo
          ? "В демо звонки не записываются, но любую встречу архива можно проиграть так, будто она идёт сейчас."
          : "Начните запись в приложении на Mac, и звонок откроется здесь сам. Без звонка можно проиграть встречу из архива."
      }</p>
      ${
        meetings && !meetings.length
          ? html`<${Empty}>В архиве нет встреч: загрузите аудио во вкладке «База знаний» или
              импортируйте расшифровку.</${Empty}>`
          : html`
        <form class="card replay" onSubmit=${submit}>
          <label>Встреча
            <select value=${chosen} onChange=${(e) => setMeetingId(e.currentTarget.value)}>
              ${(meetings || []).map(
                (m) => html`<option value=${String(m.id)}>${m.title}</option>`,
              )}
            </select>
          </label>
          <div class="field"><span>Скорость</span>
            <${Switch} label="Скорость" value=${speed} onChange=${setSpeed}
              options=${SPEEDS.map((x) => [x, `${x}×`])} /></div>
          <label class="check"><input type="checkbox" checked=${summarize}
            onChange=${(e) => setSummarize(e.currentTarget.checked)} />
            ${
              demo
                ? "Собирать саммари по ходу (для архива оно подготовлено заранее)"
                : "Собирать саммари по ходу встречи"
            }</label>
          <button type="submit" disabled=${!chosen || starting}>
            ${starting ? "Запускаю…" : "Проиграть"}</button>
        </form>`
      }
      <${ErrorBox} error=${error || (meetings ? null : listError)} />
    </div>`;
}

// `call`: the session the Mac agent is recording now, found by the app (app.mjs).
export function LivePage({ demo, call }) {
  const [session, setSession] = useState(() => sessionStorage.getItem("liveSession"));
  const [title, setTitle] = useState("");
  const [state, setState] = useState("idle");
  const [source, setSource] = useState(null);
  const [savedId, setSavedId] = useState(null);
  const [segments, setSegments] = useState([]);
  const [summary, setSummary] = useState(null);
  const [notices, setNotices] = useState([]);
  const [error, setError] = useState(null);
  const [lost, setLost] = useState(false); // the event stream dropped and is reconnecting
  const [view, setView] = useState("summary");
  const [following, setFollowing] = useState(true);
  const refs = useRef(new Map());
  const list = useRef(null);

  function attach(info) {
    sessionStorage.setItem("liveSession", info.id);
    setTitle(info.title);
    setState("live");
    setView("summary");
    setFollowing(true);
    setSession(info.id);
  }

  function leave() {
    forgetSession();
    setSession(null);
    setState("idle");
  }

  // A call the Mac agent is recording opens here without a click.
  useEffect(() => {
    if (call && call.id !== session) attach(call);
  }, [call?.id]);

  // The call is in the archive now: the side panel must show it.
  useEffect(() => {
    if (savedId) reloadMeetings();
  }, [savedId]);

  // One EventSource per session; it reconnects by itself and resumes after the last id.
  // The first connection asks for a snapshot: a tab opened (or reloaded) late in a long
  // call gets the screen in one event instead of replaying every event since the start.
  useEffect(() => {
    if (!session) return undefined;
    setSegments([]);
    setSummary(null);
    setNotices([]);
    setSource(null);
    setSavedId(null);
    setLost(false);
    let received = false;
    const source = new EventSource(`/api/live/${session}/events?snapshot=1`);
    source.onopen = () => setLost(false);
    source.addEventListener("snapshot", (e) => {
      const data = parseEvent(e);
      if (!data) return;
      received = true;
      setState(data.state);
      if (data.title) setTitle(data.title);
      setSource(data.source);
      setSavedId(data.meeting_id || null);
      setSegments(data.segments);
      setSummary(data.summary);
      setNotices(data.notices);
      if (data.state === "ended") source.close();
    });
    source.addEventListener("status", (e) => {
      const data = parseEvent(e);
      if (!data) return;
      received = true;
      setState(data.state);
      if (data.title) setTitle(data.title);
      if (data.source) setSource(data.source);
      if (data.meeting_id) setSavedId(data.meeting_id);
      if (data.state === "ended") source.close();
    });
    source.addEventListener("segment", (e) => {
      const seg = parseEvent(e);
      if (seg) setSegments((all) => applySegment(all, seg));
    });
    source.addEventListener("summary", (e) => {
      const data = parseEvent(e);
      if (data) setSummary(data);
    });
    source.addEventListener("notice", (e) => {
      const data = parseEvent(e);
      if (data) setNotices((n) => [...n.slice(-4), data]);
    });
    source.onerror = () => {
      if (source.readyState !== EventSource.CLOSED) {
        // Reconnecting by itself; say so, or a dead server looks like a quiet meeting.
        if (received) setLost(true);
        return;
      }
      setLost(false);
      if (!received) {
        // Unknown session (e.g. the server restarted): forget it instead of retrying.
        leave();
      } else {
        setState((s) => (s === "live" ? "ended" : s));
      }
    };
    return () => source.close();
  }, [session]);

  // Keep the newest line in view unless the user scrolled up to read.
  useEffect(() => {
    const box = list.current;
    if (box && following) box.scrollTop = box.scrollHeight;
  }, [segments, following]);

  async function start(body) {
    setError(null);
    try {
      const { session: info } = await send("POST", "/api/live/replay", body);
      attach(info);
    } catch (exc) {
      setError(exc);
    }
  }

  async function stop() {
    if (!session) return;
    try {
      await send("POST", `/api/live/${session}/stop`);
    } catch (exc) {
      setError(exc);
    }
  }

  function jump(seconds) {
    const target =
      segments.find((s) => s.t_start <= seconds && seconds <= s.t_end) ||
      segments.find((s) => s.t_start >= seconds);
    if (!target) return;
    setFollowing(false);
    showInList(refs.current.get(target.id));
  }

  if (!session) return html`<${StartReplay} demo=${demo} onStart=${start} error=${error} />`;

  const live = state === "live";
  const voices = voicesOf(segments);
  const duration = segments.reduce((end, s) => Math.max(end, s.t_end), 0);
  return html`
    <div class="split">
      <div class="split-main">
        <header class="page-head">
          <div>
            <h1>${title || "Звонок"}</h1>
            <p class="muted">
              ${
                live
                  ? html`<i class="live-dot" aria-hidden="true"></i>
                    ${source === "agent" ? "Идёт звонок с Mac" : "Идёт проигрывание"}`
                  : "Встреча закончена"
              }
              ${savedId ? html` · <a href=${`#/archive/${savedId}`}>открыть в архиве</a>` : null}
            </p>
          </div>
          <span class="clock" title="Время последней реплики">${formatTime(duration)}</span>
          ${
            live
              ? html`<button type="button" onClick=${stop}>Остановить</button>`
              : html`<button type="button" class="secondary" onClick=${leave}>Закрыть</button>`
          }
        </header>
        ${
          lost && live
            ? html`<p class="notice" role="status">
                Связь с сервером потеряна, переподключаюсь…</p>`
            : null
        }
        <${ErrorBox} error=${error} />
        <${TapePanel} segments=${segments} voices=${voices} duration=${duration}
          summary=${summary} live=${live} onSeek=${jump} />
        ${segments.length ? null : html`<p class="muted wait">Ждём первую реплику…</p>`}
        <div class="transcript">
          <ol class="segments" ref=${list} aria-label="Расшифровка"
            onScroll=${(e) => {
              const box = e.currentTarget;
              setFollowing(box.scrollHeight - box.scrollTop - box.clientHeight < 40);
            }}>
            ${segments.map(
              (s) => html`<${SegmentLine} key=${s.id} segment=${s} voice=${voiceKey(voices, s)}
              onRef=${(el) => (el ? refs.current.set(s.id, el) : refs.current.delete(s.id))} />`,
            )}
          </ol>
          ${
            live && !following
              ? html`<button type="button" class="secondary small to-end"
                  onClick=${() => setFollowing(true)}>К последней реплике</button>`
              : null
          }
        </div>
      </div>
      <aside class="split-side">
        <${Switch} label="Что показать" value=${view} onChange=${setView}
          options=${[["summary", "Саммари"], ["ask", "Вопросы"]]} />
        <${AskPanel} liveSessionId=${session} onJump=${jump}
          examples=${demo ? demo.examples : null}
          showThread=${view === "ask"} onAsk=${() => setView("ask")}
          placeholder="Вопрос по встрече и базе">
          ${
            summary
              ? html`<${SummaryView} summary=${summary} onJump=${jump} />`
              : html`<p class="muted">${
                  live
                    ? "Саммари появится, когда наберётся достаточно реплик."
                    : "Встреча закончилась, саммари нет."
                }</p>`
          }
          ${notices.map((n) => html`<p class=${`notice ${n.level}`}>${n.message}</p>`)}
        </${AskPanel}>
      </aside>
    </div>`;
}
