/* Unit tests for lib/format.js -- pure functions, no browser, no DOM.
   Run: node --test frontend/tests */

import { test } from "node:test";
import assert from "node:assert/strict";

import { fmtBytes, fmtCount, fmtDuration, fmtNum, fmtRel, fmtTime, plural } from "../js/lib/format.js";

test("fmtNum: whole numbers separated, fewer decimals for larger values, exponential for tiny ones", () => {
  assert.deepEqual([0, 7, 1234567, 123.456, 12.345, 2.5, 0.12345, 0.001, 0.000123456].map(fmtNum),
    ["0", "7", "1,234,567", "123.5", "12.35", "2.500", "0.1235", "0.001000", "1.23e-4"]);
  for (const v of [null, undefined, NaN, Infinity]) assert.equal(fmtNum(v), "—");
});

test("fmtDuration: the largest unit that still says something, fractions only where they matter", () => {
  assert.deepEqual([0, 0.35, 1.23, 5, 45, 90, 120, 3600, 3700, 90_000].map(fmtDuration),
    ["0s", "350ms", "1.2s", "5s", "45s", "1m 30s", "2m 00s", "1h 00m", "1h 01m", "1d 1h"]);
});

test("fmtDuration: absent or nonsensical input is a dash, never a guess", () => {
  for (const v of [NaN, -1, Infinity, undefined, null]) assert.equal(fmtDuration(v), "—");
});

test("sizes and counts read as a person expects them", () => {
  assert.deepEqual([0, 950, 4200, 2_500_000, 3_200_000_000].map(fmtBytes), ["0 B", "950 B", "4 kB", "2.5 MB", "3.2 GB"]);
  assert.equal(fmtCount(12288), "12,288");
  assert.deepEqual([plural(1, "image"), plural(0, "image"), plural(1200, "image")], ["1 image", "0 images", "1,200 images"]);
});

test("fmtRel: relative time, and an unparseable timestamp claims nothing", () => {
  const now = Date.now();
  assert.equal(fmtRel(now), "just now");
  assert.equal(fmtRel(now - 30_000), "30s ago");
  assert.equal(fmtRel(now - 300_000), "5m ago");
  assert.equal(fmtRel(now - 7_200_000), "2h ago");
  assert.equal(fmtRel(now - 172_800_000), "2d ago");
  assert.equal(fmtRel(NaN), "—");
  assert.equal(fmtRel(undefined), "—");
});

test("fmtTime: absent ISO string is an em dash", () => {
  assert.equal(fmtTime(null), "—");
  assert.equal(fmtTime(""), "—");
  assert.equal(fmtTime(undefined), "—");
  // A real one renders wall clock plus relative; only assert it is not
  // the em dash and carries the parenthetical, since the wall-clock
  // part is locale-dependent.
  const rendered = fmtTime("2026-10-02T10:00:00Z");
  assert.notEqual(rendered, "—");
  assert.match(rendered, /\(.+\)$/);
});
