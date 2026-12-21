import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { dayLabel, groupByDate } from "../../src/meeting_copilot/web/meetings.mjs";
import { tapePaths, voicesToSpans } from "../../src/meeting_copilot/web/ui.mjs";

const NOW = new Date(2026, 11, 21, 15, 0);

describe("meetings.mjs dates", () => {
  it("groupByDate names recent days, then months, and keeps the order", () => {
    const list = [
      { id: 1, started_at: "2026-12-21T09:00:00" },
      { id: 2, started_at: "2026-12-20" },
      { id: 3, started_at: "2026-12-15" },
      { id: 4, started_at: "2026-11-26" },
      { id: 5, started_at: "2026-11-10" },
      { id: 6, started_at: "2025-11-10" },
      { id: 7, started_at: null },
    ];
    assert.deepEqual(
      groupByDate(list, NOW).map((g) => [g.label, g.meetings.map((m) => m.id)]),
      [
        ["Сегодня", [1]],
        ["Вчера", [2]],
        ["Последние 7 дней", [3]],
        ["Ноябрь", [4, 5]],
        ["Ноябрь 2025", [6]],
        ["Без даты", [7]],
      ],
    );
  });

  it("dayLabel adds the year only when it is another one", () => {
    assert.equal(dayLabel("2026-11-26", NOW), "26 ноября");
    assert.equal(dayLabel("2025-11-26", NOW), "26 ноября 2025");
    assert.equal(dayLabel(null, NOW), "");
    assert.equal(dayLabel("не дата", NOW), "не дата");
  });
});

describe("ui.mjs tape", () => {
  it("voicesToSpans joins neighbouring cells of one voice", () => {
    assert.deepEqual(voicesToSpans("mm.tb"), [
      ["me", 0, 2],
      ["me", 4, 5],
      ["them", 3, 5],
    ]);
    assert.deepEqual(voicesToSpans("xx"), [["mixed", 0, 2]]);
    assert.deepEqual(voicesToSpans(""), []);
    assert.deepEqual(voicesToSpans(null), []);
  });

  it("tapePaths draws each voice on its lane and nothing without a length", () => {
    const paths = tapePaths(
      [
        ["them", 0, 5],
        ["me", 5, 10],
      ],
      10,
      0,
    );
    assert.match(paths.them, /^M0\.0 0h/);
    assert.match(paths.me, /^M\d+\.\d [1-9]/);
    assert.equal(paths.mixed, "");
    assert.deepEqual(tapePaths([["me", 0, 1]], 0), { them: "", me: "", mixed: "" });
  });

  it("tapePaths keeps a very short phrase visible and ignores unknown channels", () => {
    const width = Number(tapePaths([["me", 0, 0.01]], 3600).me.match(/h([\d.]+)v/)[1]);
    assert.ok(width >= 1.5);
    assert.equal(tapePaths([["robot", 0, 1]], 10).me, "");
  });
});
