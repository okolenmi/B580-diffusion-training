// How many columns a grid of pictures gets in a box: the choice that makes the pictures largest, so a node stretched taller or wider re-flows its pictures.
import test from "node:test";
import assert from "node:assert/strict";
import { fitColumns } from "../js/board/fit_grid.js";

const box = (width, height, extra = {}) => ({ count: 4, aspect: 1, width, height, gap: 6, caption: 0, ...extra });

test("four square pictures: a square box makes 2 x 2", () => {
  const { cols, rows } = fitColumns(box(400, 400));
  assert.deepEqual([cols, rows], [2, 2]);
});

test("a wide, low box puts them in a row; a tall, narrow one in a column", () => {
  assert.equal(fitColumns(box(1200, 300)).cols, 4);
  assert.equal(fitColumns(box(300, 1200)).cols, 1);
});

test("a caption under every picture takes height from the cells", () => {
  assert.equal(fitColumns(box(700, 420, { caption: 0 })).cols, 2);
  assert.equal(fitColumns(box(700, 420, { caption: 120 })).cols, 4);
});

test("a single picture or none still gives one cell; tall pictures prefer more columns", () => {
  assert.deepEqual(fitColumns(box(300, 300, { count: 1 })), { cols: 1, rows: 1, size: 300 });
  assert.equal(fitColumns(box(300, 300, { count: 0 })).cols, 1);
  assert.ok(fitColumns(box(600, 600, { count: 6, aspect: 0.5 })).cols >= fitColumns(box(600, 600, { count: 6, aspect: 2 })).cols);
});
