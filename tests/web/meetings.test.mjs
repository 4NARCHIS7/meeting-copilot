import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { dayLabel, groupByDate } from "../../src/meeting_copilot/web/meetings.mjs";
import {
  speakerName,
  tapePaths,
  voiceKey,
  voicesOf,
  voicesToSpans,
} from "../../src/meeting_copilot/web/ui.mjs";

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

describe("ui.mjs voices", () => {
  const LABELS = { me: "Я", them: "Собеседник", mixed: "Спикер" };
  const seg = (channel, speaker, t_start = 0, t_end = t_start + 1) => ({
    channel,
    speaker,
    label: LABELS[channel],
    t_start,
    t_end,
  });
  const keys = (segments) => {
    const voices = voicesOf(segments);
    return segments.map((s) => voiceKey(voices, s));
  };

  it("speakerName gives a name, a number, or the side", () => {
    assert.equal(speakerName(seg("them", null)), "Собеседник");
    assert.equal(speakerName(seg("them", "2")), "Собеседник 2");
    assert.equal(speakerName(seg("mixed", "10")), "Спикер 10");
    assert.equal(speakerName(seg("them", "Олег 2")), "Олег 2");
  });

  it("a side that is one person keeps the side's colour", () => {
    assert.deepEqual(keys([seg("me", null), seg("them", null)]), ["me", "them"]);
    assert.deepEqual(keys([seg("mixed", "Олег")]), ["mixed"]);
  });

  it("several people get colours in the order they spoke; a name changes no colour", () => {
    const lines = [seg("them", "2"), seg("me", null), seg("them", "1"), seg("them", null)];
    assert.deepEqual(keys(lines), ["voice-1", "me", "voice-2", "rest"]);
    lines[0] = seg("them", "Олег");
    assert.deepEqual(keys(lines), ["voice-1", "me", "voice-2", "rest"]);
  });

  it("there are five colours, and nobody shares one", () => {
    const crowd = ["1", "2", "3", "4", "5", "6", "7"].map((n) => seg("mixed", n));
    assert.deepEqual(keys(crowd).slice(3), ["voice-4", "voice-5", "rest", "rest"]);
  });

  it("voicesOf adds up what each person said and knows who is a person", () => {
    const voices = voicesOf([
      seg("them", "1", 0, 4),
      seg("them", null, 4, 5),
      seg("them", "1", 5, 7),
      seg("them", "2", 7, 8),
    ]);
    assert.deepEqual(
      voices.map((v) => [v.speaker, v.seconds, v.person]),
      [
        ["1", 6, true],
        [null, 1, false],
        ["2", 1, true],
      ],
    );
    assert.equal(voicesOf([seg("them", null)])[0].person, true);
  });

  it("tapePaths draws every voice of a side on that side's lane", () => {
    const paths = tapePaths(
      [
        ["them", 0, 1, "voice-1"],
        ["them", 1, 2, "voice-2"],
        ["me", 2, 3],
      ],
      3,
    );
    assert.match(paths["voice-2"], /^M\d+\.\d 0h/);
    assert.equal(paths.them, "");
    assert.ok(paths.me);
  });
});
