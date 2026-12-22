// Talking to the backend. Every request that changes something carries X-MC-Client: the
// server refuses such requests without it, which other web sites cannot forge (CSRF).

const CLIENT = { "X-MC-Client": "web" };

// Fired after anything that may change /api/config (a question spent quota or budget).
// Input limits as the server checks them (meeting_copilot/constants.py; a test keeps them equal).
export const MAX_TITLE_CHARS = 200;
export const MAX_QUESTION_CHARS = 1000;
export const MAX_QUERY_CHARS = 1000;
export const MAX_ISSUE_TITLE_CHARS = 120;
export const MAX_REASON_CHARS = 1000;
export const MAX_SPEAKER_CHARS = 40;

export const CONFIG_STALE = "mc:config-stale";
export function configChanged() {
  dispatchEvent(new Event(CONFIG_STALE));
}

async function failure(response) {
  let detail = response.statusText || `HTTP ${response.status}`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") detail = body.detail;
    else if (body.detail) detail = "Неверный запрос";
  } catch {
    // not JSON: keep the status text
  }
  return new Error(detail);
}

// Whether the server answers. A request that cannot reach it marks it unreachable (the header
// says so and looks for it now and then), the next answer marks it back, and RECONNECTED
// tells the pages to load again what they could not.
export const CONNECTION = "mc:connection";
export const RECONNECTED = "mc:reconnected";
export const OFFLINE = "Нет связи с сервером";
let reachable = true;
export const isReachable = () => reachable;

function mark(ok) {
  if (ok === reachable) return;
  reachable = ok;
  dispatchEvent(new Event(CONNECTION));
  if (ok) dispatchEvent(new Event(RECONNECTED));
}

// The proxy in front of the server (Caddy in the demo) answers, the app behind it does not.
// The app itself says 502 when a service it calls failed (the model, GitHub), always as JSON
// with the reason: then the server is there, and the reason is what the user must read.
const GATEWAY_DOWN = new Set([502, 504]);
const gatewayDown = (response) =>
  GATEWAY_DOWN.has(response.status) &&
  !response.headers.get("content-type")?.startsWith("application/json");

// fetch() rejects with a browser-made TypeError ("Failed to fetch") when the server cannot
// be reached; say it in the UI's language. Aborts pass through unchanged.
async function request(url, init) {
  let response;
  try {
    response = await fetch(url, init);
  } catch (exc) {
    if (exc instanceof TypeError) {
      mark(false);
      throw new Error(OFFLINE);
    }
    throw exc;
  }
  if (gatewayDown(response)) {
    mark(false);
    throw new Error(OFFLINE);
  }
  mark(true);
  return response;
}

// Runs fn every ms while the page is visible, and at once when it is shown again: a hidden tab
// asks the server nothing. Returns the function that stops it.
export function every(ms, fn) {
  const tick = () => {
    if (!document.hidden) fn();
  };
  const timer = setInterval(tick, ms);
  document.addEventListener("visibilitychange", tick);
  return () => {
    clearInterval(timer);
    document.removeEventListener("visibilitychange", tick);
  };
}

export async function getJSON(url) {
  const response = await request(url);
  if (!response.ok) throw await failure(response);
  return response.json();
}

export async function send(method, url, body) {
  const response = await request(url, {
    method,
    headers: { ...CLIENT, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export async function upload(url, form) {
  const response = await request(url, { method: "POST", headers: CLIENT, body: form });
  if (!response.ok) throw await failure(response);
  return response.json();
}

// Server-Sent Events parser for streamed fetch bodies (EventSource can only GET).
// Follows the SSE rules that matter here: "\r\n", "\r" and "\n" all end a line (proxies may
// rewrite line endings), a blank line ends an event, several "data:" lines join with "\n",
// and an unfinished event at the end of the stream is dropped.
export function createSSEParser(onEvent) {
  let buffer = "";

  function dispatch(block) {
    let event = "message";
    const data = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue; // comment / keep-alive
      const colon = line.indexOf(":");
      const field = colon < 0 ? line : line.slice(0, colon);
      let value = colon < 0 ? "" : line.slice(colon + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "event") event = value;
      else if (field === "data") data.push(value);
    }
    if (!data.length) return;
    let parsed;
    try {
      parsed = JSON.parse(data.join("\n"));
    } catch {
      console.warn("SSE: skipped an event that is not JSON:", event);
      return;
    }
    onEvent(event, parsed);
  }

  function drain() {
    // A "\r" at the very end may be the first half of "\r\n": wait for the next chunk.
    buffer = buffer.replace(/\r\n|\r(?!$)/g, "\n");
    for (;;) {
      const end = buffer.indexOf("\n\n");
      if (end < 0) break;
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      dispatch(block);
    }
  }

  return {
    feed(text) {
      buffer += text;
      drain();
    },
    end() {
      buffer = buffer.replace(/\r$/, "\n");
      drain(); // whatever is left has no closing blank line: not an event
      buffer = "";
    },
  };
}

export async function postStream(url, body, onEvent, signal) {
  const response = await request(url, {
    method: "POST",
    headers: { ...CLIENT, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw await failure(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = createSSEParser(onEvent);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parser.feed(decoder.decode(value, { stream: true }));
  }
  parser.feed(decoder.decode()); // flush a multi-byte character split at the very end
  parser.end();
}

export function formatTime(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${String(m).padStart(2, "0")}:${s}`;
}

export function formatDate(iso) {
  if (!iso) return "";
  const date = new Date(iso.length === 10 ? `${iso}T00:00:00` : iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleDateString("ru-RU");
}
