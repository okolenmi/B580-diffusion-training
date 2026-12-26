import assert from "node:assert/strict";
import test from "node:test";

import { TaskProgress, describe } from "../js/lib/task_progress.js";

const frame = (done, seconds, extra = {}) => ({ node: "n1", title: "Captioning", state: "progress", done, total: 100, seconds, ...extra });

test("speed and time left come from the node's own clock, so a replay of old frames gives the same answer", () => {
  const tasks = new TaskProgress();
  tasks.apply(frame(0, 0, { state: "started" }));
  for (let i = 1; i <= 10; i++) tasks.apply(frame(i * 4, i * 2));  // 2 images a second
  const now = tasks.of("n1");
  assert.equal(now.done, 40);
  assert.ok(Math.abs(now.rate - 2) < 1e-9, `rate ${now.rate}`);
  assert.ok(Math.abs(now.left - 30) < 1e-9, `left ${now.left}`);
  assert.equal(describe(now, "Tagging"), "Tagging: 40 of 100 · 2.0 images/s · about 30s left");
});

test("only the last half minute decides the speed", () => {
  const tasks = new TaskProgress();
  tasks.apply(frame(0, 0, { state: "started" }));
  tasks.apply(frame(1, 60));       // a minute for the first image
  for (let i = 1; i <= 20; i++) tasks.apply(frame(1 + i * 5, 60 + i * 2));  // then 2.5 a second
  assert.ok(Math.abs(tasks.of("n1").rate - 2.5) < 1e-9);
});

test("a task without a total, or without a speed yet, is described without numbers it does not have", () => {
  const tasks = new TaskProgress();
  tasks.apply({ node: "n1", title: "Loading the caption model", state: "started", done: 0, total: null, seconds: 0 });
  assert.equal(describe(tasks.of("n1"), "Describing"), "Describing: loading the caption model…");
  tasks.apply(frame(0, 0, { state: "started" }));
  assert.equal(describe(tasks.of("n1"), "Describing"), "Describing: 0 of 100");
  assert.equal(describe(null, "Describing"), "Describing…");
});

test("a new task of the same node starts from zero and frames of other kinds are ignored", () => {
  const tasks = new TaskProgress();
  tasks.apply(frame(50, 20));
  tasks.apply({ node: "n1", title: "Other", state: "started", done: 0, total: 5, seconds: 0 });
  assert.equal(tasks.of("n1").done, 0);
  tasks.apply({ type: "connected" });
  tasks.apply(null);
  assert.equal(tasks.of("missing"), null);
});

test("a long estimate is worded to the minute", () => {
  assert.equal(describe({ done: 1, total: 100, rate: 0.5, left: 197, state: "progress", title: "T" }, "Tagging"),
    "Tagging: 1 of 100 · 2.0 s per image · about 3 min left");
});
