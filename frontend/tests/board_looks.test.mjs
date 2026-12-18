/* Unit tests for board/looks.js and board/monitor_plan.js: the room each kind of display needs, and the layout a new monitor view
   starts with (grouped, headed, nothing overlapping, nothing on that is off by default). Pure. */

import assert from "node:assert/strict";
import test from "node:test";

import { containerOf, defaultSize, flows, groupOf, lookOf, minRows, monitorDisplays, monitorPx, planMonitor, gridMetrics, sizeOf } from "../js/board/model.js";

const display = (name, kind, size, group, extra = {}) => ({ name, kind, title: name, size, group, ...extra });
const modules = {
  nodes: [
    { id: "t", known: true, displays: [
      display("progress", "progress", [12, 2], "overview"), display("loss", "chart", [12, 7], "loss"), display("lr", "chart", [6, 4], "loss"),
      display("memory", "chart", [12, 6], "memory"), display("speed", "chart", [6, 4], "speed"), display("timing", "chart", [12, 5], "speed", { on_by_default: false }),
    ] },
    { id: "s", known: true, displays: [display("grid", "compare", [12, 6], "pictures")] },
    { id: "x", known: false, displays: [display("ghost", "line", [12, 1], "overview")] },
  ],
};

const overlap = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

test("a descriptor without a known group is part of the overview", () => {
  assert.equal(groupOf({ group: "memory" }), "memory");
  assert.equal(groupOf({ group: "nope" }), "overview");
  assert.equal(groupOf(undefined), "overview");
});

test("a chart is never given less than it needs, whatever size it asks for; a line stays thin", () => {
  assert.ok(monitorPx(display("c", "chart", [6, 2], "loss")) >= 340);
  assert.equal(monitorPx(display("c", "chart", [12, 12], "loss")), 12 * 36 + 30);
  assert.ok(monitorPx(display("l", "line", [12, 1], "files")) < 100);
  const { rowPx, gapPx } = gridMetrics(1);
  assert.ok(minRows(display("c", "chart", [6, 2], "loss"), rowPx, gapPx) * rowPx >= 300);
});

test("a chart added from the tray gets the same room, on the coarse and the fine grid", () => {
  const ref = { scope: "node", node: "t", kind: "display", name: "lr" };
  const coarse = defaultSize(ref, modules, 12, false, 1);
  const fine = defaultSize(ref, modules, 24, false, 2);
  assert.ok(coarse[1] >= 7, `coarse rows ${coarse[1]}`);
  assert.equal(fine[1], coarse[1] * 2);
});

test("the displays of a new monitor come in group order, nodes in graph order, and leave out what is off by default or has no known node", () => {
  const found = monitorDisplays(modules).map((f) => `${f.group}:${f.ref.name}`);
  assert.deepEqual(found, ["overview:progress", "loss:loss", "loss:lr", "speed:speed", "memory:memory", "pictures:grid"]);
  assert.ok(!found.some((f) => f.endsWith("timing")) && !found.some((f) => f.endsWith("ghost")));
});

test("the plan puts a heading before every group, keeps cards inside the columns and overlapping nothing", () => {
  const cards = planMonitor(modules, { columns: 12 });
  const headings = cards.filter((c) => c.ref.scope === "note");
  assert.deepEqual(headings.map((c) => c.options.text), ["Overview", "Loss", "Speed", "Memory", "Pictures"]);
  for (const c of cards) assert.ok(c.x >= 0 && c.x + c.w <= 12 && c.w >= 1 && c.h >= 1, `${c.id} inside`);
  for (let i = 0; i < cards.length; i++) for (let j = i + 1; j < cards.length; j++) assert.ok(!overlap(cards[i], cards[j]), `${cards[i].id} and ${cards[j].id}`);
  const ids = cards.map((c) => c.id);
  assert.equal(new Set(ids).size, ids.length);
});

test("a group starts below the one before it, and small cards share a row", () => {
  const cards = planMonitor(modules, { columns: 12 });
  const at = (name) => cards.find((c) => c.ref.name === name);
  assert.ok(at("group-loss").y >= at("progress").y + at("progress").h);
  assert.ok(at("loss").y >= at("group-loss").y + at("group-loss").h);
  assert.ok(at("lr").y >= at("loss").y + at("loss").h, "a full-width chart takes its own row");
});

test("the same graph always gives the same plan, and the fine grid scales rows and columns", () => {
  assert.deepEqual(planMonitor(modules, { columns: 12 }), planMonitor(modules, { columns: 12 }));
  const coarse = planMonitor(modules, { columns: 12, grid: 1 });
  const fine = planMonitor(modules, { columns: 24, grid: 2 });
  assert.equal(fine.find((c) => c.ref.name === "loss").w, 24);
  assert.ok(fine.find((c) => c.ref.name === "loss").h >= coarse.find((c) => c.ref.name === "loss").h * 2 - 1);
});

test("ids already taken by other cards are not reused", () => {
  const cards = planMonitor(modules, { columns: 12 }, new Set(["b1", "b2", "b3"]));
  assert.ok(cards.every((c) => !["b1", "b2", "b3"].includes(c.id)));
});

test("a display that gives no size takes what its kind takes: bars and lines stay compact, pictures get the whole row", () => {
  const bare = (kind) => ({ name: kind, kind, title: kind, group: "overview" });
  assert.deepEqual(["progress", "scalar", "line", "result", "text", "chart", "image", "compare"].map((k) => containerOf(bare(k))),
    ["meter", "meter", "console", "readout", "console", "plot", "picture", "picture"]);
  assert.equal(sizeOf(bare("image"))[0], 12);
  assert.equal(sizeOf(bare("scalar"))[0], 3);
  assert.ok(monitorPx(bare("progress")) < 80 && monitorPx(bare("line")) < 80, "a bar and a sentence are not given a tall box");
  assert.ok(flows(bare("image")) && flows(bare("compare")) && !flows(bare("chart")));
  assert.deepEqual(sizeOf({ kind: "chart", size: [12, 7] }), [12, 7], "an author's size still wins");
  assert.ok(lookOf({ kind: "nonsense" }).px > 0, "an unknown kind still gets a box");
});
