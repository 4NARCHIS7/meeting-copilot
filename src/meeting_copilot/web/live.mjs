// Live screen: transcript as it is spoken, rolling summary and questions about the meeting.
// Fed by a live session over Server-Sent Events (docs/live-protocol.md): a replay of a
// stored meeting, or a call recorded by the Mac agent. A call opens here by itself.

import { every, getJSON, send } from "./api.mjs";
import { AskPanel } from "./ask.mjs";
import { Empty, ErrorBox, html, SegmentLine, SummaryView, useReconnects } from "./ui.mjs";
import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";

const SPEEDS = [1, 5, 20];
const AGENT_POLL_MS = 3000; // how often the screen looks for a call from the Mac agent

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

export function LivePage({ demo }) {
  const [meetings, setMeetings] = useState([]);
  const [meetingId, setMeetingId] = useState("");
  const [speed, setSpeed] = useState(5);
  const [summarize, setSummarize] = useState(true);
  const [session, setSession] = useState(() => sessionStorage.getItem("liveSession"));
  const [title, setTitle] = useState("");
  const [state, setState] = useState("idle");
  const [source, setSource] = useState(null);
  const [savedId, setSavedId] = useState(null);
  const [segments, setSegments] = useState([]);
  const [summary, setSummary] = useState(null);
  const [notices, setNotices] = useState([]);
  const [error, setError] = useState(null);
  const [starting, setStarting] = useState(false); // a replay request is on its way
  const [lost, setLost] = useState(false); // the event stream dropped and is reconnecting
  const refs = useRef(new Map());
  const list = useRef(null);
  const follow = useRef(true);
  const current = useRef(session);
  current.current = session;
  const reconnects = useReconnects();

  useEffect(() => {
    getJSON("/api/meetings")
      .then((data) => {
        setMeetings(data.meetings);
        setMeetingId((id) => id || (data.meetings.length ? String(data.meetings[0].id) : ""));
        setError(null);
      })
      .catch(setError);
  }, [reconnects]);

  function attach(info) {
    sessionStorage.setItem("liveSession", info.id);
    setTitle(info.title);
    setState("live");
    setSession(info.id);
  }

  // Local mode: a call the Mac agent is recording opens here without a click.
  useEffect(() => {
    if (demo) return undefined;
    let gone = false;
    async function look() {
      try {
        const { sessions } = await getJSON("/api/live");
        const call = sessions.find((s) => s.source === "agent" && s.state === "live");
        if (!gone && call?.id && call.id !== current.current) attach(call);
      } catch {
        // Not shown here: a server out of reach is shown in the header, which looks for it,
        // and the next look tries again.
      }
    }
    look();
    const stop = every(AGENT_POLL_MS, look);
    return () => {
      gone = true;
      stop();
    };
  }, [demo]);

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
        sessionStorage.removeItem("liveSession");
        setSession(null);
        setState("idle");
      } else {
        setState((s) => (s === "live" ? "ended" : s));
      }
    };
    return () => source.close();
  }, [session]);

  // Keep the newest line in view unless the user scrolled up to read.
  useEffect(() => {
    const box = list.current;
    if (box && follow.current) box.scrollTop = box.scrollHeight;
  }, [segments]);

  async function start() {
    if (starting) return; // a double click must not start two replays
    setStarting(true);
    setError(null);
    try {
      const { session: info } = await send("POST", "/api/live/replay", {
        meeting_id: Number(meetingId),
        speed,
        summarize,
      });
      attach(info);
    } catch (exc) {
      setError(exc);
    } finally {
      setStarting(false);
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
    follow.current = false;
    refs.current.get(target.id)?.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  return html`
    <div class="live">
      <section class="panel controls">
        <label>Встреча для проигрывания
          <select value=${meetingId} onChange=${(e) => setMeetingId(e.currentTarget.value)}>
            ${meetings.map((m) => html`<option value=${String(m.id)}>${m.title}</option>`)}
          </select>
        </label>
        <label>Скорость
          <select value=${String(speed)} onChange=${(e) => setSpeed(Number(e.currentTarget.value))}>
            ${SPEEDS.map((s) => html`<option value=${String(s)}>${s}×</option>`)}
          </select>
        </label>
        <label class="check"><input type="checkbox" checked=${summarize}
          onChange=${(e) => setSummarize(e.currentTarget.checked)} />
          ${
            demo
              ? "скользящее саммари (для архива — заранее подготовленное)"
              : "скользящее саммари (LLM)"
          }</label>
        <button type="button" disabled=${!meetingId || state === "live" || starting}
          onClick=${start}>Запустить</button>
        <button type="button" class="secondary" disabled=${state !== "live"}
          onClick=${stop}>Остановить</button>
        <span class=${`state state-${state}`}>${
          { idle: "нет сессии", live: "идёт", ended: "закончена" }[state] || state
        }</span>
        ${source === "agent" ? html`<span class="badge">звонок с Mac</span>` : null}
        ${
          lost && state === "live"
            ? html`<span class="notice" role="status">
            Связь с сервером потеряна, переподключаюсь…</span>`
            : null
        }
        ${
          !demo
            ? html`<p class="muted">Звонок с Mac откроется здесь сам, как только запустится
          агент (<code>agent/.build/release/mc-agent</code>, см. agent/README.md).</p>`
            : null
        }
      </section>
      <${ErrorBox} error=${error} />
      ${
        !meetings.length
          ? html`<${Empty}>В архиве нет встреч: загрузите аудио или импортируйте
          транскрипт на вкладке «База знаний».</${Empty}>`
          : null
      }
      <div class="live-grid">
        <section class="panel transcript">
          <h3>${title || "Транскрипт"}</h3>
          ${
            savedId
              ? html`<p class="muted">Звонок сохранён в архив: <a
            href=${`#/archive/${savedId}`}>открыть встречу</a></p>`
              : null
          }
          <ol class="segments" ref=${list}
            onScroll=${(e) => {
              const box = e.currentTarget;
              follow.current = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
            }}>
            ${segments.map(
              (s) => html`<${SegmentLine} key=${s.id} segment=${s}
              onRef=${(el) => (el ? refs.current.set(s.id, el) : refs.current.delete(s.id))} />`,
            )}
          </ol>
          ${session && !segments.length ? html`<p class="muted">Ждём первую реплику…</p>` : null}
        </section>
        <aside class="side">
          <section class="panel">
            <h3>Саммари</h3>
            ${
              summary
                ? html`<${SummaryView} summary=${summary} onJump=${jump} />`
                : html`<p class="muted">${
                    !summarize
                      ? "Выключено."
                      : state === "ended"
                        ? "Сессия закончилась, саммари не получилось."
                        : "Появится, когда наберётся достаточно реплик."
                  }</p>`
            }
            ${notices.map((n) => html`<p class=${`notice ${n.level}`}>${n.message}</p>`)}
          </section>
          <section class="panel">
            <h3>${state === "idle" ? "Вопрос по базе" : "Вопрос по встрече и базе"}</h3>
            ${
              state === "idle"
                ? html`<p class="muted small">Звонка сейчас нет: вопрос уйдёт в архив
              встреч и документы. Во время звонка или проигрывания в ответ войдёт и то, что сказано
              в нём.</p>`
                : null
            }
            <${AskPanel} liveSessionId=${state === "idle" ? null : session} onJump=${jump}
              examples=${demo ? demo.examples : null}
              placeholder="Например: что сейчас решили по релизу?" />
          </section>
        </aside>
      </div>
    </div>`;
}
