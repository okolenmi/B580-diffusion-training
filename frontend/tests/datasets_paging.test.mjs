// Loading of the open dataset: the shapes of the whole view come first, then pictures are fetched by id in the order the mosaic
// asked for. The layout's automatic top-up must not hammer a failing or empty endpoint while a person's own movement may try
// again; a stale request must not leave the loader switched off; a new reading order keeps what is cached.
import test from "node:test";
import assert from "node:assert/strict";
import { datasets } from "../js/datasets/client.js";
import { LibraryState } from "../js/datasets/library_state.js";

const ids = (n) => Array.from({ length: n }, (_, i) => `i${i}`);
const item = (id) => ({ id, captions: {}, sets: [] });

/** A state over 500 pictures whose first page is already loaded; `respond(ids)` answers each lookup. */
async function state(respond = (list) => list.map(item)) {
  const asked = [];
  datasets.shapes = async () => ({ ids: ids(500), ratios: ids(500).map(() => 1) });
  datasets.lookup = async (_name, list) => { asked.push(list); return respond(list); };
  const s = new LibraryState("d", () => {});
  await s.load();
  asked.length = 0;
  return { s, asked };
}

test("the first page is the first 80 ids of the sequence, asked for by id", async () => {
  const { s } = await state();
  assert.equal(s.total, 500);
  assert.equal(s.items.length, 80);
  assert.deepEqual(s.order, ids(500).slice(0, 80));
});

test("a failed page is not requested again by the automatic top-up, but by moving on", async () => {
  let fail = false;
  const { s, asked } = await state((list) => { if (fail) throw new Error("down"); return list.map(item); });
  fail = true;
  await s.loadMore();
  await s.loadMore();
  await s.loadMore();
  assert.equal(asked.length, 1);
  fail = false;
  await s.loadMore(true);
  assert.equal(s.items.length, 160);
  assert.equal(asked.length, 2);
});

test("an empty page stops the loop too", async () => {
  let empty = false;
  const { s, asked } = await state((list) => (empty ? [] : list.map(item)));
  empty = true;
  await s.loadMore();
  await s.loadMore();
  assert.equal(asked.length, 1);
});

test("a new view clears the stall", async () => {
  let empty = false;
  const { s } = await state((list) => (empty ? [] : list.map(item)));
  empty = true;
  await s.loadMore();
  assert.equal(s.stalled, true);
  datasets.lookup = async (_name, list) => list.map(item);
  await s.load();
  assert.equal(s.stalled, false);
  assert.equal(s.items.length, 80);
});

test("a page that finishes after the view changed does not switch loading off for the newer request", async () => {
  let release;
  let releaseFresh;
  let armed = false;
  const gate = new Promise((r) => { release = r; });
  const freshGate = new Promise((r) => { releaseFresh = r; });
  const { s } = await state(async (list) => { if (list[0] === "i80") await gate; else if (armed) await freshGate; return list.map(item); });
  const more = s.loadMore();
  armed = true;
  const fresh = s.load();           // newer view: loading stays on until it ends
  await new Promise((r) => setTimeout(r, 0));
  release();
  await more;
  assert.equal(s.loading, true);
  releaseFresh();
  await fresh;
  assert.equal(s.loading, false);
});

test("a new reading order keeps the cached prefix and fetches only the rest, following the new order", async () => {
  const { s, asked } = await state();
  const flipped = ids(500).reverse();
  assert.equal(s.arrange(flipped), true);
  assert.equal(s.items.length, 0, "the loaded part is a prefix of the new order, and nothing cached starts it");
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(s.order, flipped.slice(0, 80));
  assert.deepEqual(asked.at(-1), flipped.slice(0, 80));
  assert.equal(s.arrange(flipped), false, "the same order again changes nothing");
  s.arrange(ids(500));
  assert.deepEqual(s.order, ids(500).slice(0, 80), "the first page is still cached and comes back without a request");
});

test("select all takes every id of the view without asking the server", async () => {
  const { s, asked } = await state();
  s.selectAll();
  assert.equal(s.selection.size, 500);
  assert.equal(asked.length, 0);
});
