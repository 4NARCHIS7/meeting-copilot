import assert from "node:assert/strict";
import { test } from "node:test";

import { applySegment } from "../../src/meeting_copilot/web/live.mjs";

const seg = (id, t_start, text, final = true) => ({ id, t_start, text, final });

test("lines stay in the order they were spoken, even when channels finish out of order", () => {
  let all = [];
  all = applySegment(all, seg(1, 0, "я первый"));
  all = applySegment(all, seg(3, 10, "третий"));
  all = applySegment(all, seg(2, 5, "второй, позже готов"));
  assert.deepEqual(
    all.map((s) => s.id),
    [1, 2, 3],
  );
});

test("a final replaces its draft, and a final with no text takes the line back", () => {
  let all = [seg(1, 0, "черн", false)];
  all = applySegment(all, seg(1, 0, "черновик стал финалом"));
  assert.deepEqual(all, [seg(1, 0, "черновик стал финалом")]);
  all = applySegment(all, seg(1, 0, ""));
  assert.deepEqual(all, []); // an echo of the loudspeakers, dropped
});
