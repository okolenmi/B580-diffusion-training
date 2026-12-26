/* Unit tests for lib/format.js -- pure functions, no browser, no DOM.
   Run: node --test frontend/tests */

import { test } from "node:test";
import assert from "node:assert/strict";

import { fmtBytes, fmtCount, fmtDuration, fmtNum, fmtRel, fmtTime, plural } from "../js/lib/format.js";

test("fmtNum: fixed decimals when there is room, exponential when not", () => {
  assert.equal(fmtNum(null), "—");
  assert.equal(fmtNum(undefined), "—");
  // 0 is below both fixed-decimal thresholds, so it takes the
  // exponential branch -- pinned because it looks like a bug and is not.
  assert.equal(fmtNum(0), "0.00e+0");
  assert.equal(fmtNum(1), "1.0000");
  assert.equal(fmtNum(0.001), "0.00100");
  assert.equal(fmtNum(0.5), "0.50000");
  assert.equal(fmtNum(0.0005), "5.00e-4");
  assert.equal(fmtNum(9123.4568), "9123.5", "large magnitudes need no more decimals");
});

test("fmtDuration: the largest unit that still says something, fractions only where they matter", () => {
  assert.deepEqual([0, 0.35, 1.23, 5, 45, 90, 120, 3600, 3700, 90_000].map(fmtDuration),
    ["0s", "350ms", "1.2s", "5s", "45s", "1m 30s", "2m", "1h 00m", "1h 01m", "1d 1h"]);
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
