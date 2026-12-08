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

test("the plot reads the grid the other way round: a column per prompt, a row per step, the newest last", async () => {
  const { plotModel } = await import("../js/board/compare_grid.js");
  const grid = readGrid(frame({ columns: [0, 250], rows: [{ label: "a fox · seed 1", title: "a fox, long text · seed 1", cells: ["f0", "f1"] }, { label: "a cat · seed 1", cells: ["c0", null] }] }), "grid");
  const plot = plotModel(grid);
  assert.deepEqual(plot.columns.map((c) => [c.label, c.title]), [["a fox · seed 1", "a fox, long text · seed 1"], ["a cat · seed 1", "a cat · seed 1"]]);
  assert.deepEqual(plot.rows.map((r) => [r.key, r.label]), [["0", "step 0"], ["250", "step 250"]]);
  assert.deepEqual(plot.rows[1].cells, ["f1", null], "a prompt with no picture for a step has a gap, not a neighbour's picture");
});
