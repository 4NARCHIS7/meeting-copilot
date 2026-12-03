// Live screen: transcript as it is spoken, rolling summary and questions about the meeting.
// Fed by a live session over Server-Sent Events (docs/live-protocol.md). Today the source is
// a replay of a stored meeting; the Mac capture agent will feed the very same events.

import { useEffect, useRef, useState } from "./vendor/preact-hooks.mjs";
import { getJSON, send } from "./api.mjs";
import { AskPanel } from "./ask.mjs";
import { Empty, ErrorBox, SegmentLine, SummaryView, html } from "./ui.mjs";

const SPEEDS = [1, 5, 20];

export function LivePage({ demo }) {
  const [meetings, setMeetings] = useState([]);
  const [meetingId, setMeetingId] = useState("");
  const [speed, setSpeed] = useState(5);
  const [summarize, setSummarize] = useState(true);
  const [session, setSession] = useState(() => sessionStorage.getItem("liveSession"));
  const [title, setTitle] = useState("");
  const [state, setState] = useState("idle");
  const [segments, setSegments] = useState([]);
  const [summary, setSummary] = useState(null);
  const [notices, setNotices] = useState([]);
  const [error, setError] = useState(null);
  const refs = useRef(new Map());
  const list = useRef(null);
  const follow = useRef(true);

  useEffect(() => {
    getJSON("/api/meetings")
      .then((data) => {
        setMeetings(data.meetings);
        if (data.meetings.length) setMeetingId(String(data.meetings[0].id));
      })
      .catch(setError);
  }, []);

  // One EventSource per session; it reconnects by itself and resumes after the last id.
  useEffect(() => {
    if (!session) return undefined;
    setSegments([]);
    setSummary(null);
    setNotices([]);
    const source = new EventSource(`/api/live/${session}/events`);
    source.addEventListener("status", (e) => {
      const data = JSON.parse(e.data);
      setState(data.state);
      if (data.title) setTitle(data.title);
      if (data.state === "ended") source.close();
    });
    source.addEventListener("segment", (e) => {
      const seg = JSON.parse(e.data);
      setSegments((all) => {
        const i = all.findIndex((s) => s.id === seg.id); // same id replaces (partial -> final)
        if (i < 0) return [...all, seg];
        const copy = all.slice();
        copy[i] = seg;
        return copy;
      });
    });
    source.addEventListener("summary", (e) => setSummary(JSON.parse(e.data)));
    source.addEventListener("notice", (e) => setNotices((n) => [...n.slice(-4), JSON.parse(e.data)]));
    let received = false;
    source.addEventListener("status", () => { received = true; });
    source.onerror = () => {
      if (source.readyState !== EventSource.CLOSED) return; // still reconnecting by itself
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
    setError(null);
    try {
      const { session: info } = await send("POST", "/api/live/replay", {
        meeting_id: Number(meetingId),
        speed,
        summarize,
      });
      sessionStorage.setItem("liveSession", info.id);
      setTitle(info.title);
      setState("live");
      setSession(info.id);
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
    const target = segments.find((s) => s.t_start <= seconds && seconds <= s.t_end)
      || segments.find((s) => s.t_start >= seconds);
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
          ${demo ? "скользящее саммари (для архива — заранее подготовленное)" : "скользящее саммари (LLM)"}</label>
        <button type="button" disabled=${!meetingId || state === "live"} onClick=${start}>Запустить</button>
        <button type="button" class="secondary" disabled=${state !== "live"} onClick=${stop}>Остановить</button>
        <span class=${`state state-${state}`}>${{ idle: "нет сессии", live: "идёт", ended: "закончена" }[state] || state}</span>
      </section>
      <${ErrorBox} error=${error} />
      ${!meetings.length ? html`<${Empty}>В архиве нет встреч: загрузите аудио или импортируйте транскрипт на вкладке «База знаний».</${Empty}>` : null}
      <div class="live-grid">
        <section class="panel transcript">
          <h3>${title || "Транскрипт"}</h3>
          <ol class="segments" ref=${list}
            onScroll=${(e) => {
              const box = e.currentTarget;
              follow.current = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
            }}>
            ${segments.map((s) => html`<${SegmentLine} key=${s.id} segment=${s}
              onRef=${(el) => (el ? refs.current.set(s.id, el) : refs.current.delete(s.id))} />`)}
          </ol>
          ${session && !segments.length ? html`<p class="muted">Ждём первую реплику…</p>` : null}
        </section>
        <aside class="side">
          <section class="panel">
            <h3>Саммари</h3>
            ${summary ? html`<${SummaryView} summary=${summary} onJump=${jump} />`
              : html`<p class="muted">${summarize ? "Появится, когда наберётся достаточно реплик." : "Выключено."}</p>`}
            ${notices.map((n) => html`<p class=${`notice ${n.level}`}>${n.message}</p>`)}
          </section>
          <section class="panel">
            <h3>Вопрос по встрече и базе</h3>
            <${AskPanel} liveSessionId=${state === "idle" ? null : session} onJump=${jump}
              examples=${demo ? demo.examples : null}
              placeholder="Например: что сейчас решили по релизу?" />
          </section>
        </aside>
      </div>
    </div>`;
}
