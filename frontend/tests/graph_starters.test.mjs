// Quick workflow: which required answers are still missing, so the dialog can say so before asking the server.
import test from "node:test";
import assert from "node:assert/strict";
import { missingRequired } from "../js/graph/starters.js";

const starter = { options: [
  { name: "model", label: "Checkpoint", required: true },
  { name: "dataset", label: "Dataset", required: true },
  { name: "name", label: "Adapter name" },
  { name: "output", label: "Output folder", required: true },
] };

test("every required field without an answer is named, in the dialog's order", () => {
  assert.deepEqual(missingRequired(starter, {}), ["Checkpoint", "Dataset", "Output folder"]);
});

test("an answer, even a number, counts; blank text and null do not", () => {
  assert.deepEqual(missingRequired(starter, { model: "a.safetensors", dataset: "  ", output: null, name: "" }), ["Dataset", "Output folder"]);
  assert.deepEqual(missingRequired(starter, { model: "a", dataset: 0, output: "out" }), []);
});

test("a field that is not required never blocks", () => {
  assert.deepEqual(missingRequired({ options: [{ name: "rank", label: "Rank" }] }, {}), []);
});
