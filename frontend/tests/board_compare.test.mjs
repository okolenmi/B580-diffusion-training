/* The grid of training samples the `compare` display reads from a frame. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { readGrid } from "../js/board/compare_grid.js";

const frame = (grid) => ({ step: 4, grid });

test("columns and rows come through as reported", () => {
  const { columns, rows } = readGrid(frame({ columns: [0, 2, 4], rows: [{ label: "a fox", cells: ["a/0", "a/1", "a/2"] }] }), "grid");
  assert.deepEqual(columns, [0, 2, 4]);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].label, "a fox");
});

test("the signature moves when a column or a path does, and only then", () => {
  const rows = [{ label: "a fox", cells: ["a/0", "a/1"] }];
  const a = readGrid(frame({ columns: [0, 2], rows }), "grid").signature;
  assert.equal(readGrid({ step: 5, grid: { columns: [0, 2], rows: [{ label: "renamed", cells: ["a/0", "a/1"] }] } }, "grid").signature, a, "a label is not a picture");
  assert.notEqual(readGrid(frame({ columns: [0, 2, 4], rows: [{ label: "a fox", cells: ["a/0", "a/1", "a/2"] }] }), "grid").signature, a);
  assert.notEqual(readGrid(frame({ columns: [0, 2], rows: [{ label: "a fox", cells: ["a/0", "a/1b"] }] }), "grid").signature, a, "a replaced picture is drawn again");
});

test("no frame, another key or a malformed grid read as empty instead of throwing", () => {
  for (const bad of [null, undefined, {}, frame(null), frame({ columns: "x", rows: 3 }), frame({ columns: [0], rows: [null, { label: "no cells" }] })]) {
    const { columns, rows } = readGrid(bad, "grid");
    assert.ok(Array.isArray(columns) && Array.isArray(rows) && rows.length === 0);
  }
});
