import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { createSSEParser, formatTime } from "../../src/meeting_copilot/web/api.mjs";
import { idFrom, parseRoute } from "../../src/meeting_copilot/web/app.mjs";
import {
  DEFAULT_QUICK_ACTIONS,
  QUICK_ACTIONS_KEY,
  formatAnswerForCopy,
  loadQuickActions,
  saveQuickActions,
} from "../../src/meeting_copilot/web/ask.mjs";
import {
  formatIssueStatus,
  formatLabelsInput,
  isEditableStatus,
  isSafeIssueUrl,
  parseLabelsInput,
} from "../../src/meeting_copilot/web/issues.mjs";
import {
  formatFolderError,
  formatFolderReason,
  placeLabel,
} from "../../src/meeting_copilot/web/kb.mjs";
import { applySegment } from "../../src/meeting_copilot/web/live.mjs";

describe("app.mjs route helpers", () => {
  it("parseRoute parses default, archive with timestamp, kb doc, and unknown routes", () => {
    const empty = parseRoute("");
    assert.equal(empty.tab, "live");
    assert.deepEqual(empty.parts, []);
    assert.equal(empty.params.get("t"), null);

    const root = parseRoute("#/");
    assert.equal(root.tab, "live");
    assert.deepEqual(root.parts, []);

    const archive = parseRoute("#/archive/42?t=125&foo=bar");
    assert.equal(archive.tab, "archive");
    assert.deepEqual(archive.parts, ["archive", "42"]);
    assert.equal(archive.params.get("t"), "125");
    assert.equal(archive.params.get("foo"), "bar");

    const doc = parseRoute("#/kb/doc/7");
    assert.equal(doc.tab, "kb");
    assert.deepEqual(doc.parts, ["kb", "doc", "7"]);

    const unknown = parseRoute("#/nosuch");
    assert.equal(unknown.tab, "nosuch");
    assert.deepEqual(unknown.parts, ["nosuch"]);
  });

  it("idFrom accepts only positive integers without leading zeros", () => {
    assert.equal(idFrom("1"), 1);
    assert.equal(idFrom("42"), 42);
    assert.equal(idFrom("0"), null);
    assert.equal(idFrom("01"), null);
    assert.equal(idFrom("-5"), null);
    assert.equal(idFrom("abc"), null);
    assert.equal(idFrom("12abc"), null);
    assert.equal(idFrom(""), null);
    assert.equal(idFrom(null), null);
    assert.equal(idFrom(undefined), null);
  });
});

describe("api.mjs SSE parser and time formatting", () => {
  it("createSSEParser parses events, defaults, comments, CRLF/CR, and multiline data", () => {
    const received = [];
    const parser = createSSEParser((event, data) => received.push({ event, data }));

    parser.feed(": keep-alive\n\n");
    parser.feed('event: delta\ndata: {"text":"привет"}\n\n');
    parser.feed('data: {"text":\n');
    parser.feed('data: "мир"}\n\n');
    parser.feed('event: done\r\ndata: {"ok":true}\r\n\r\n');
    parser.feed('data: {"split":1}\r');
    parser.feed("\n\rdata: 2\n\n");
    parser.feed('event: unfinished\ndata: {"dropped":true}');
    parser.end();

    assert.deepEqual(received, [
      { event: "delta", data: { text: "привет" } },
      { event: "message", data: { text: "мир" } },
      { event: "done", data: { ok: true } },
      { event: "message", data: { split: 1 } },
      { event: "message", data: 2 },
    ]);
  });

  it("createSSEParser skips invalid JSON events without throwing", () => {
    const received = [];
    const warnings = [];
    const origWarn = console.warn;
    console.warn = (...args) => warnings.push(args);
    try {
      const parser = createSSEParser((event, data) => received.push({ event, data }));
      parser.feed("event: broken\ndata: {not-json}\n\n");
      parser.feed('event: answer\ndata: {"text":"ok"}\n\n');
      parser.end();
    } finally {
      console.warn = origWarn;
    }

    assert.equal(warnings.length, 1);
    assert.deepEqual(received, [{ event: "answer", data: { text: "ok" } }]);
  });

  it("formatTime formats seconds into MM:SS and H:MM:SS", () => {
    assert.equal(formatTime(0), "00:00");
    assert.equal(formatTime(null), "00:00");
    assert.equal(formatTime(-12), "00:00");
    assert.equal(formatTime(59.9), "00:59");
    assert.equal(formatTime(65), "01:05");
    assert.equal(formatTime(3661), "1:01:01");
  });
});

describe("live.mjs segment reducer", () => {
  it("applySegment inserts sorted by t_start, replaces drafts, and withdraws empty finals", () => {
    const s1 = applySegment([], { id: "a", t_start: 10, text: "второй", final: false });
    const s2 = applySegment(s1, { id: "b", t_start: 4, text: "первый", final: true });
    assert.deepEqual(s2.map((s) => s.id), ["b", "a"]);

    const s3 = applySegment(s2, { id: "a", t_start: 10, text: "второй финал", final: true });
    assert.equal(s3.length, 2);
    assert.equal(s3[1].text, "второй финал");
    assert.equal(s3[1].final, true);

    const s4 = applySegment(s3, { id: "c", t_start: 7, text: "", final: false });
    assert.deepEqual(s4.map((s) => s.id), ["b", "c", "a"]);

    const s5 = applySegment(s4, { id: "c", t_start: 7, text: "", final: true });
    assert.deepEqual(s5.map((s) => s.id), ["b", "a"]);
    assert.equal(s1.length, 1);
  });
});

describe("kb.mjs formatting helpers", () => {
  it("placeLabel formats slide and page labels", () => {
    assert.equal(placeLabel("pdf", 3), "стр. 3");
    assert.equal(placeLabel("pptx", 5), "слайд 5");
    assert.equal(placeLabel("pdf", 0), "");
    assert.equal(placeLabel("pptx", null), "");
  });

  it("formatFolderReason translates structured reason_code and falls back for legacy rows", () => {
    assert.equal(formatFolderReason(null), "");
    assert.match(formatFolderReason({ reason_code: "too_large" }), /слишком большой/);
    assert.match(formatFolderReason({ reason_code: "symlink" }), /символическая/);
    assert.match(formatFolderReason({ reason_code: "no_text" }), /не найдено текста/);
    assert.match(formatFolderReason({ reason_code: "no_ocr" }), /macOS/);
    assert.match(formatFolderReason({ reason_code: "ocr_disabled" }), /отключён/);
    assert.equal(
      formatFolderReason({ reason_code: "ocr_pending", ocr_pending: 4 }),
      "ждёт распознавания текста (страниц: 4)",
    );
    assert.match(
      formatFolderReason({ reason_code: "ocr_page_limit", ocr_pending: 12 }),
      /осталось по лимиту: 12/,
    );
    assert.match(formatFolderReason({ reason_code: "ocr_page_limit" }), /достигнут лимит OCR/);
    assert.match(formatFolderReason({ reason_code: "hidden_content" }), /скрытые/);
    assert.match(formatFolderReason({ reason_code: "unsupported" }), /неподдерживаемый/);
    assert.match(formatFolderReason({ reason_code: "encrypted" }), /паролем/);
    assert.match(formatFolderReason({ reason_code: "damaged" }), /повреждён/);
    assert.equal(
      formatFolderReason({ reason_code: "timeout", attempts: 2 }),
      "превышено время чтения файла (попыток: 2)",
    );
    assert.equal(
      formatFolderReason({ reason_code: "crashed", attempts: 3 }),
      "сбой обработчика при чтении файла (попыток: 3)",
    );
    assert.equal(
      formatFolderReason({ reason_code: "ocr_failed", attempts: 3 }),
      "не удалось распознать скан (попыток: 3)",
    );
    assert.equal(
      formatFolderReason({ reason: "legacy English reason", status: "failed" }),
      "legacy English reason",
    );
    assert.equal(formatFolderReason({ status: "skipped" }), "skipped");
  });

  it("formatFolderError translates error_code and falls back to error string", () => {
    assert.equal(formatFolderError(null), "");
    assert.match(formatFolderError({ error_code: "folder_unavailable" }), /недоступна/);
    assert.match(formatFolderError({ error_code: "file_limit_reached" }), /лимит файлов/);
    assert.equal(formatFolderError({ error: "fallback message" }), "fallback message");
    assert.equal(formatFolderError({}), "");
  });
});

describe("ask.mjs copy formatting and Quick Actions storage", () => {
  it("DEFAULT_QUICK_ACTIONS contains manual compare_decisions action", () => {
    const compare = DEFAULT_QUICK_ACTIONS.find((a) => a.id === "compare_decisions");
    assert.ok(compare);
    assert.equal(compare.label, "Сверить с прошлыми решениями");
    assert.ok(compare.prompt.length > 10);
  });

  it("formatAnswerForCopy formats answers, citations, errors, and cancelled drafts", () => {
    assert.equal(formatAnswerForCopy(null), "");

    const formatted = formatAnswerForCopy({
      question: "Когда релиз?",
      answer: {
        text: "Релиз в пятницу [1].",
        citations: [
          { number: 1, citation: "Планёрка, 01:10", quote: "Релиз в пятницу." },
          { number: 2, citation: "arch.md", quote: "" },
        ],
      },
    });
    assert.equal(
      formatted,
      [
        "Вопрос: Когда релиз?",
        "Релиз в пятницу [1].",
        "Источники:\n[1] Планёрка, 01:10 — «Релиз в пятницу.»\n[2] arch.md",
      ].join("\n\n"),
    );

    assert.equal(
      formatAnswerForCopy({ question: "Q", error: "Лимит исчерпан" }),
      "Вопрос: Q\n\nОшибка: Лимит исчерпан",
    );
    assert.equal(
      formatAnswerForCopy({ question: "Q", stopped: true, draft: "Черновик" }),
      "Вопрос: Q\n\nЧерновик\n\n(Ответ отменён.)",
    );
    assert.equal(
      formatAnswerForCopy({ question: "Q", stopped: true, draft: "" }),
      "Вопрос: Q\n\nОтвет отменён.",
    );
  });

  it("loadQuickActions and saveQuickActions normalize, clone defaults, and tolerate errors", () => {
    const defaults = loadQuickActions(null);
    assert.deepEqual(defaults, DEFAULT_QUICK_ACTIONS);
    defaults[0].label = "Mutated";
    assert.equal(DEFAULT_QUICK_ACTIONS[0].label, "Сверить с прошлыми решениями");

    const store = new Map();
    const storage = {
      getItem: (k) => store.get(k) ?? null,
      setItem: (k, v) => store.set(k, v),
    };

    const saved = saveQuickActions(storage, [
      { id: " ", label: "  Моё действие  ", prompt: "  Проверь статус  " },
      { label: "Без текста", prompt: "   " },
      null,
    ]);
    assert.deepEqual(saved, [{ id: "custom_1", label: "Моё действие", prompt: "Проверь статус" }]);
    assert.deepEqual(loadQuickActions(storage), saved);

    store.set(QUICK_ACTIONS_KEY, "[]");
    assert.deepEqual(loadQuickActions(storage), []);

    store.set(QUICK_ACTIONS_KEY, "{bad json");
    assert.deepEqual(loadQuickActions(storage), DEFAULT_QUICK_ACTIONS);

    store.set(QUICK_ACTIONS_KEY, JSON.stringify([{ label: "", prompt: "" }]));
    assert.deepEqual(loadQuickActions(storage), DEFAULT_QUICK_ACTIONS);

    const throwingStorage = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("quota");
      },
    };
    assert.deepEqual(loadQuickActions(throwingStorage), DEFAULT_QUICK_ACTIONS);
    assert.deepEqual(saveQuickActions(throwingStorage, [{ id: "x", label: "L", prompt: "P" }]), [
      { id: "x", label: "L", prompt: "P" },
    ]);
  });
});

describe("issues.mjs status, URL, and label helpers", () => {
  it("formatIssueStatus and isEditableStatus handle all lifecycle states", () => {
    assert.equal(formatIssueStatus("draft"), "Черновик");
    assert.equal(formatIssueStatus("creating"), "Создаётся…");
    assert.equal(formatIssueStatus("created"), "Создана");
    assert.equal(formatIssueStatus("rolled_back"), "Отозвана");
    assert.equal(formatIssueStatus("failed"), "Ошибка");
    assert.equal(formatIssueStatus("custom"), "custom");
    assert.equal(formatIssueStatus(null), "—");

    assert.equal(isEditableStatus("draft"), true);
    assert.equal(isEditableStatus("failed"), true);
    assert.equal(isEditableStatus("creating"), false);
    assert.equal(isEditableStatus("created"), false);
    assert.equal(isEditableStatus("rolled_back"), false);
    assert.equal(isEditableStatus(null), false);
  });

  it("isSafeIssueUrl accepts only http/https URLs", () => {
    assert.equal(isSafeIssueUrl("https://github.com/org/repo/issues/12"), true);
    assert.equal(isSafeIssueUrl("http://localhost:8080/issues/12"), true);
    assert.equal(isSafeIssueUrl("javascript:alert(1)"), false);
    assert.equal(isSafeIssueUrl("data:text/html,<h1>x</h1>"), false);
    assert.equal(isSafeIssueUrl("file:///etc/passwd"), false);
    assert.equal(isSafeIssueUrl("/org/repo/issues/12"), false);
    assert.equal(isSafeIssueUrl("   "), false);
    assert.equal(isSafeIssueUrl(null), false);
  });

  it("parseLabelsInput and formatLabelsInput normalize comma-separated labels", () => {
    assert.deepEqual(parseLabelsInput("bug, meeting-action, bug , , docs "), [
      "bug",
      "meeting-action",
      "docs",
    ]);
    assert.deepEqual(parseLabelsInput(null), []);
    assert.equal(formatLabelsInput([" bug ", "", "docs"]), "bug, docs");
    assert.equal(formatLabelsInput(null), "");
  });
});
