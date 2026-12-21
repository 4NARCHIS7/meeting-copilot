// Pure functions of the web UI, run with `node --test tests/web/` (no browser, no server).
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  createSSEParser,
  formatDate,
  formatTime,
  isReachable,
  OFFLINE,
  send,
} from "../../src/meeting_copilot/web/api.mjs";

function parse(...chunks) {
  const events = [];
  const parser = createSSEParser((type, data) => events.push([type, data]));
  for (const chunk of chunks) parser.feed(chunk);
  parser.end();
  return events;
}

test("an event ends at a blank line, whatever the line endings", () => {
  const expected = [
    ["delta", { text: "a" }],
    ["answer", { ok: true }],
  ];
  assert.deepEqual(
    parse('event: delta\ndata: {"text":"a"}\n\nevent: answer\ndata: {"ok":true}\n\n'),
    expected,
  );
  assert.deepEqual(
    parse('event: delta\r\ndata: {"text":"a"}\r\n\r\nevent: answer\r\ndata: {"ok":true}\r\n\r\n'),
    expected,
  );
  assert.deepEqual(
    parse('event: delta\rdata: {"text":"a"}\r\revent: answer\rdata: {"ok":true}\r\r'),
    expected,
  );
});

test("chunks may split anything, even a CRLF", () => {
  const text = 'event: delta\r\ndata: {"text":"привет"}\r\n\r\n';
  for (let cut = 1; cut < text.length; cut++) {
    assert.deepEqual(
      parse(text.slice(0, cut), text.slice(cut)),
      [["delta", { text: "привет" }]],
      `cut at ${cut}`,
    );
  }
});

test("data lines join with a newline; comments and unknown fields are ignored", () => {
  const events = parse(': keep-alive\n\nid: 7\ndata: {"a":\ndata: 1}\n\n');
  assert.deepEqual(events, [["message", { a: 1 }]]);
});

test("an unfinished event at the end and an event that is not JSON are dropped", (t) => {
  t.mock.method(console, "warn", () => {});
  assert.deepEqual(parse('event: a\ndata: {"x":1}'), []);
  assert.deepEqual(parse("event: a\ndata: not json\n\n", 'data: {"y":2}\n\n'), [
    ["message", { y: 2 }],
  ]);
  assert.equal(console.warn.mock.callCount(), 1);
});

test("times read as m:ss or h:mm:ss", () => {
  assert.equal(formatTime(0), "00:00");
  assert.equal(formatTime(61.9), "01:01");
  assert.equal(formatTime(3661), "1:01:01");
  assert.equal(formatTime(-5), "00:00");
  assert.equal(formatTime(undefined), "00:00");
});

test("dates in Russian, anything unreadable as it came", () => {
  assert.equal(formatDate("2026-12-19"), "19.12.2026");
  assert.equal(formatDate(""), "");
  assert.equal(formatDate("вчера"), "вчера");
});

test("a 502 with the app's reason is shown as it is, a proxy's 502 means no connection", async (t) => {
  let answer;
  t.mock.method(globalThis, "fetch", async () => answer);
  globalThis.dispatchEvent = () => true; // the browser's; Node has none
  t.after(() => delete globalThis.dispatchEvent);

  answer = Response.json({ detail: "Не удалось получить ответ модели" }, { status: 502 });
  await assert.rejects(send("POST", "/api/meetings/1/summary"), {
    message: "Не удалось получить ответ модели",
  });
  assert.equal(isReachable(), true);

  answer = new Response("", { status: 502, headers: { server: "Caddy" } });
  await assert.rejects(send("POST", "/api/meetings/1/summary"), { message: OFFLINE });
  assert.equal(isReachable(), false);

  answer = Response.json({ detail: "GitHub API 500" }, { status: 502 });
  await assert.rejects(send("POST", "/api/issues/1/confirm"), { message: "GitHub API 500" });
  assert.equal(isReachable(), true); // the app answered: it is back
});
