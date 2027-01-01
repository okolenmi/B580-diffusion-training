/* Which images an operation works on (scope.js) and what a captioning run says it will write before it starts. */

import test from "node:test";
import assert from "node:assert/strict";
import { scopesOf } from "../js/datasets/scope.js";
import { captionPlan } from "../js/datasets/caption_edit.js";

const page = (over = {}) => ({ picked: [], view: { set: "all", q: "", missing: "" }, shown: ["a", "b", "c"], total: 3, ...over });
const kinds = (scopes) => scopes.map((s) => s.kind);

test("with nothing selected or filtered there is only the whole dataset", () => {
  const [all, ...rest] = scopesOf(page());
  assert.deepEqual([all.kind, all.count, all.body, all.options, rest], ["all", 3, {}, { set: "all", only: "" }, []]);
});

test("a selection comes first and names its images", () => {
  const [first] = scopesOf(page({ picked: ["b", "c"] }));
  assert.deepEqual([first.kind, first.count, first.body, first.options], ["selection", 2, { ids: ["b", "c"] }, { set: "all", only: "b c" }]);
});

test("a set is named by its name, a filtered view by what it shows", () => {
  const [set] = scopesOf(page({ view: { set: "faces", q: "", missing: "" }, shown: ["a"] }));
  assert.deepEqual([set.body, set.options], [{ set: "faces", query: "", missing: "" }, { set: "faces", only: "" }]);
  const [found] = scopesOf(page({ view: { set: "faces", q: "hat", missing: "tags" }, shown: ["a", "b"] }));
  assert.deepEqual([found.body, found.options], [{ set: "faces", query: "hat", missing: "tags" }, { set: "all", only: "a b" }]);
});

test("a view that shows nothing is not offered, so an empty list never means everything", () => {
  assert.deepEqual(kinds(scopesOf(page({ view: { set: "all", q: "zzz", missing: "" }, shown: [] }))), ["all"]);
});

test("the plan counts what a step will write into its channel", () => {
  const counts = { images: 10, uncaptioned: { tags: 4, text: 10 } };
  const tags = { step: "tags", channel: "tags" };
  const desc = { step: "desc", channel: "text" };
  const run = { steps: [tags, desc], replace: false, limit: 0 };
  assert.deepEqual(captionPlan(counts, run), ["Tags: 4 of 10 will be tagged into tags; 6 already have a caption there.", "Description: all 10 will be described into text."]);
  assert.deepEqual(captionPlan(counts, { ...run, steps: [tags], replace: true }), ["Tags: all 10 will be tagged into tags, replacing what 6 have there."]);
  assert.deepEqual(captionPlan(counts, { ...run, steps: [desc], limit: 3 }), ["Description: the first 3 of 10 will be described into text."]);
  assert.deepEqual(captionPlan({ images: 2, uncaptioned: { tags: 0 } }, { ...run, steps: [tags] }), ["Tags: nothing to do, every chosen image already has a tags caption."]);
  assert.deepEqual(captionPlan(counts, { ...run, steps: [{ step: "tags", channel: "new_one" }] }), ["Tags: all 10 will be tagged into new_one."]);
});
