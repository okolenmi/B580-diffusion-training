/* Unit tests for lib/side_nav.js -- which section of Settings or Help is being read. */

import assert from "node:assert/strict";
import test from "node:test";

import { sectionAt } from "../js/lib/side_nav.js";

test("the section under the reading line is current, not the one barely showing at the top", () => {
  const boxes = [{ id: "a", top: -400, bottom: 30 }, { id: "b", top: 30, bottom: 700 }, { id: "c", top: 700, bottom: 1100 }];
  const none = { atTop: false, atBottom: false };
  assert.equal(sectionAt(boxes, 320, none), "b"); // a's last 30px are visible, b is what is read
  assert.equal(sectionAt([{ id: "a", top: 0, bottom: 100 }, { id: "b", top: 140, bottom: 900 }], 120, none), "a"); // in a gap: the nearer one
});

test("at either end of the scroll the first or last section is current, as the line may never reach them", () => {
  const boxes = [{ id: "a", top: 0, bottom: 200 }, { id: "b", top: 200, bottom: 900 }, { id: "z", top: 900, bottom: 960 }];
  assert.equal(sectionAt(boxes, 400, { atTop: true, atBottom: false }), "a");
  assert.equal(sectionAt(boxes, 400, { atTop: false, atBottom: true }), "z");
  assert.equal(sectionAt([], 0, { atTop: false, atBottom: false }), null);
});
