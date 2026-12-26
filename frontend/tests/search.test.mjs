/* Unit tests for lib/search.js -- matching typed words against names and help text, and marking where they are. */
import assert from "node:assert/strict";
import test from "node:test";

import { filterNames, markParts, matches, wordsOf } from "../js/lib/search.js";

test("every word must occur, in any case and any order; listed names are skipped", () => {
  const names = ["styles/ink/Line.safetensors", "styles/paint/oil.safetensors", "chars/Fox.safetensors"];
  assert.deepEqual(wordsOf("  Ink  LINE "), ["ink", "line"]);
  assert.deepEqual(filterNames(names, "line ink").shown, ["styles/ink/Line.safetensors"]);
  assert.deepEqual(filterNames(names, "", { skip: ["chars/Fox.safetensors"] }).shown.length, 2);
  assert.deepEqual(filterNames(names, "nothing"), { shown: [], total: 0 });
});

test("the page is cut at the limit but the count is of everything that matched", () => {
  const names = Array.from({ length: 1000 }, (_, i) => `lora_${i}.safetensors`);
  const page = filterNames(names, "lora", { limit: 50 });
  assert.equal(page.shown.length, 50);
  assert.equal(page.total, 1000);
  assert.equal(page.shown[0], "lora_0.safetensors");
});

test("matches are marked where the words occur, overlapping ones merged", () => {
  assert.deepEqual(markParts("Fox_ink", ["ink", "fox"]), [{ text: "Fox", hit: true }, { text: "_", hit: false }, { text: "ink", hit: true }]);
  assert.deepEqual(markParts("abcd", ["abc", "bcd"]), [{ text: "abcd", hit: true }]);
  assert.deepEqual(markParts("plain", []), [{ text: "plain", hit: false }]);
});

test("every word must be in the text, in any order and case; nothing typed keeps everything", () => {
  const block = "Lower the batch size or the resolution when a run does not fit in memory";
  assert.ok(matches(block, "  "));
  assert.ok(matches(block, "MEMORY batch"));
  assert.ok(!matches(block, "memory tokenizer"));
});

test("a text is cut around every word, touching hits joining into one piece", () => {
  assert.deepEqual(markParts("Run the run", ["run"]), [{ text: "Run", hit: true }, { text: " the ", hit: false }, { text: "run", hit: true }]);
  assert.deepEqual(markParts("batchsize", ["batch", "size"]), [{ text: "batchsize", hit: true }]);
});
