import assert from "node:assert/strict";
import { test } from "node:test";

import { placeLabel } from "../../src/meeting_copilot/web/kb.mjs";
import { sourceHref } from "../../src/meeting_copilot/web/ui.mjs";

test("a citation opens the moment of a meeting or the document page", () => {
  assert.equal(sourceHref({ kind: "meeting", source_id: 4, t_start: 75.8 }), "#/archive/4?t=75");
  assert.equal(sourceHref({ kind: "document", source_id: 9 }), "#/kb/doc/9");
  assert.equal(sourceHref({ kind: "live" }), null);
});

test("slides are named as slides, other pages as pages", () => {
  assert.equal(placeLabel("pptx", 3), "слайд 3");
  assert.equal(placeLabel("pdf", 3), "стр. 3");
  assert.equal(placeLabel("md", null), "");
});
