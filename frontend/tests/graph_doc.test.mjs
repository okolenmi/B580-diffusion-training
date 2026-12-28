/* graph document model: wires, uids, round trip, addons, copy and paste. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { GraphDoc, GRAPH_FORMAT, endpointHost, newUid } from "../js/graph/doc.js";
import { eventWireProblem, fieldValues, groupPorts, isVisible, portVisible, wireProblem } from "../js/lib/ports.js";

const port = (name, type, extra = {}) => ({ name, label: name, type, type_mro: [type, "object"], ...extra });
const SHAPES = {
  Source: { inputs: [], outputs: [port("y", "int", { type_mro: ["int", "float", "object"] })], events_out: [{ name: "tick", payload: "StepFinished", payload_mro: ["StepFinished", "EventType"] }], events_in: [] },
  Sink: { inputs: [port("x", "float"), port("many", "float", { multi: true }), port("note", "str", { widget_only: true })], outputs: [port("z", "float")], events_in: [{ name: "tick", payload: "EventType" }], events_out: [] },
  Other: { inputs: [port("x", "str")], outputs: [], events_in: [], events_out: [] },
};
const makeDoc = () => {
  let n = 0;
  return new GraphDoc({ shapeOf: (node) => SHAPES[node.class_name] || null, random: () => ((n++ * 7919) % 1000) / 1000 });
};

test("uids are n_ plus six base32 characters and never repeat", () => {
  const taken = new Set();
  for (let i = 0; i < 50; i++) {
    const uid = newUid(taken, Math.random);
    assert.match(uid, /^n_[a-z2-7]{6}$/);
    assert.ok(!taken.has(uid));
    taken.add(uid);
  }
});

test("a single-input port keeps one wire, a multi port keeps them in order", () => {
  const d = makeDoc();
  const a = d.addNode("Source"), b = d.addNode("Source"), s = d.addNode("Sink");
  assert.ok(d.connect(a.uid, "y", s.uid, "x").ok);
  const second = d.connect(b.uid, "y", s.uid, "x");
  assert.equal(second.replaced.length, 1);
  assert.deepEqual(d.edgesInto(s.uid, "x").map((e) => e.from_node), [b.uid]);
  d.connect(a.uid, "y", s.uid, "many");
  d.connect(b.uid, "y", s.uid, "many");
  assert.deepEqual(d.edgesInto(s.uid, "many").map((e) => e.from_node), [a.uid, b.uid]);
  d.reorderInto(s.uid, "many", 1, 0);
  assert.deepEqual(d.edgesInto(s.uid, "many").map((e) => e.from_node), [b.uid, a.uid]);
});

test("wire checks: type, widget-only, self loop, cycle", () => {
  const d = makeDoc();
  const a = d.addNode("Source"), s = d.addNode("Sink"), o = d.addNode("Other");
  assert.match(d.connect(a.uid, "y", o.uid, "x").reason, /does not satisfy/);
  assert.match(d.connect(a.uid, "y", s.uid, "note").reason, /takes no wire/);
  assert.match(d.connect(s.uid, "z", s.uid, "x").reason, /itself/);
  const t = d.addNode("Sink");
  d.connect(a.uid, "y", s.uid, "x");
  d.connect(s.uid, "z", t.uid, "x");
  assert.match(d.connect(t.uid, "z", s.uid, "many").reason, /loop/);
});

test("a wire whose port vanished stays and is reported as dangling", () => {
  let shape = SHAPES.Sink;
  const d = new GraphDoc({ shapeOf: (n) => (n.class_name === "Sink" ? shape : SHAPES[n.class_name]) });
  const a = d.addNode("Source"), s = d.addNode("Sink");
  d.connect(a.uid, "y", s.uid, "x");
  shape = { ...SHAPES.Sink, inputs: [] };
  assert.equal(d.edges.length, 1);
  assert.equal(d.dangling().length, 1);
});

test("removing a node removes its wires and emits the changes", () => {
  const d = makeDoc();
  const seen = [];
  d.on("change", (e) => seen.push(e.type));
  const a = d.addNode("Source"), s = d.addNode("Sink");
  d.connect(a.uid, "y", s.uid, "x");
  d.removeNode(a.uid);
  assert.equal(d.edges.length, 0);
  assert.deepEqual(seen, ["node:add", "node:add", "edge:add", "edge:remove", "node:remove"]);
});

test("setParam stores, removes on undefined, and ignores an equal value", () => {
  const d = makeDoc();
  const n = d.addNode("Sink");
  let count = 0;
  d.on("node:params", () => count++);
  d.setParam(n.uid, "note", "hi");
  d.setParam(n.uid, "note", "hi");
  assert.equal(count, 1);
  d.setParam(n.uid, "note", undefined);
  assert.deepEqual(d.nodes.get(n.uid).params, {});
  assert.equal(count, 2);
});

test("round trip keeps unknown keys; a run payload has no layout or views; other formats are refused", () => {
  const d = makeDoc();
  const a = d.addNode("Source", { x: 5, y: 6, title: "first" });
  d.setLayout(a.uid, { collapsed: true });
  d.setSetting("memory.vram_max_mb", 9000);
  d.setViews([{ id: "v" }]);
  d.extras.future = { keep: 1 };
  const json = d.toJSON();
  assert.equal(json.format, GRAPH_FORMAT);
  const again = GraphDoc.fromJSON(JSON.parse(JSON.stringify(json)));
  assert.deepEqual(again.toJSON(), json);
  const run = d.runPayload();
  assert.ok(!("views" in run) && !("layout" in run.nodes[0]));
  assert.equal(run.future.keep, 1);
  assert.throws(() => GraphDoc.fromJSON({ format: 2, nodes: [] }), /format 2/);
});

test("addons get readable ids; removing one drops the wires that end at it", () => {
  const d = makeDoc();
  const n = d.addNode("Sink");
  const a = d.addAddon(n.uid, "RegionLadder", { start: 9 });
  const b = d.addAddon(n.uid, "RegionLadder");
  assert.deepEqual([a.id, b.id], ["region_ladder", "region_ladder2"]);
  const src = d.addNode("Source");
  d.connectEvent(`${src.uid}`, "tick", `${n.uid}.${a.id}`, "tick");
  d.removeAddon(n.uid, a.id);
  assert.equal(d.eventEdges.length, 0);
  assert.equal(endpointHost(`${n.uid}.x`), n.uid);
  d.addAddon("graph", "EveryNSteps");
  assert.equal(d.addons[0].id, "every_n_steps");
});

test("copy and paste give new uids, keep inner wires only, and offset the layout", () => {
  const d = makeDoc();
  const a = d.addNode("Source", { x: 10, y: 10 }), s = d.addNode("Sink", { x: 300, y: 10 }), t = d.addNode("Sink");
  d.connect(a.uid, "y", s.uid, "x");
  d.connect(a.uid, "y", t.uid, "x");
  const added = d.paste(d.copy([a.uid, s.uid]), 50, 60);
  assert.equal(added.length, 2);
  assert.ok(added.every((u) => ![a.uid, s.uid, t.uid].includes(u)));
  assert.equal(d.edges.filter((e) => added.includes(e.from_node)).length, 1);
  assert.equal(d.nodes.get(added[0]).layout.x, 60);
});

test("port helpers: wire problems, visible_when, grouping", () => {
  assert.equal(wireProblem(port("y", "int", { type_mro: ["int", "float"] }), port("x", "float")), null);
  assert.ok(wireProblem(port("y", "int"), port("x", "str")));
  assert.equal(wireProblem(port("item", "Any"), port("resume", "Weights")), null, "Load's Any item satisfies a typed input, as on the server");
  assert.equal(wireProblem(port("model", "Weights"), port("item", "Any")), null, "a typed output satisfies an Any input, as on the server");
  const vaeItem = port("item", "Weights", { type_mro: ["Weights", "Savable", "object"] });
  assert.equal(wireProblem(vaeItem, port("resume", "Weights")), null, "a typed Load item satisfies a typed input of its class");
  assert.equal(wireProblem(vaeItem, port("item", "Savable")), null, "a typed Load item satisfies Save's Savable input");
  assert.ok(wireProblem(vaeItem, port("model", "OtherWeights")), "a typed item does not satisfy an input of another class");
  assert.equal(eventWireProblem({ payload: "A", payload_mro: ["A", "B"] }, { payload: "B" }), null);
  assert.ok(eventWireProblem({ payload: "A", payload_mro: ["A"] }, { payload: "B" }));
  const gated = { name: "g", visible_when: ["mode", ["a", "b"]] };
  assert.ok(isVisible(gated, { mode: "b" }) && !isVisible(gated, { mode: "c" }));
  assert.ok(!portVisible({ name: "p", advanced: true }, {}, false) && portVisible({ name: "p", advanced: true }, {}, true));
  const groups = groupPorts([{ name: "a", group: "x" }, { name: "b" }, { name: "c", group: "gone" }], [{ id: "x", label: "X" }]);
  assert.deepEqual(groups.map((g) => [g.group.id, g.ports.map((p) => p.name)]), [["main", ["b", "c"]], ["x", ["a"]]]);
  assert.deepEqual(fieldValues([{ name: "k", default: 3 }, { name: "m", default: 1 }], { m: 2 }), { k: 3, m: 2 });
});

test("a card's size is part of the document's layout, can be given back, and a frozen graph refuses it", () => {
  const doc = new GraphDoc();
  const { uid } = doc.addNode("IntNode");
  const seen = [];
  doc.on("node:resize", (e) => seen.push(e.uid));
  doc.resizeNode(uid, 420, 300);
  assert.deepEqual([doc.nodes.get(uid).layout.w, doc.nodes.get(uid).layout.h], [420, 300]);
  doc.resizeNode(uid, 420, 300);
  assert.equal(seen.length, 1, "the same size is not a change");
  assert.equal(doc.toJSON().nodes[0].layout.w, 420, "the size is saved with the graph");
  assert.equal(doc.runPayload().nodes[0].layout, undefined, "and never sent to a run");
  doc.resizeNode(uid, undefined, undefined);
  assert.equal("w" in doc.nodes.get(uid).layout || "h" in doc.nodes.get(uid).layout, false);
  doc.readOnly = true;
  doc.resizeNode(uid, 500, 100);
  assert.equal(doc.nodes.get(uid).layout.w, undefined);
});

test("an addon's input takes a wire like a node's, and is typed like one", () => {
  const KINDS = new Map([["Tap", { inputs: [port("x", "float", { required: false }), port("label", "str")] }]]);
  let n = 0;
  const d = new GraphDoc({ shapeOf: (node) => SHAPES[node.class_name] || null, addonKind: (kind) => KINDS.get(kind), random: () => ((n++ * 7919) % 1000) / 1000 });
  const source = d.addNode("Source"), sink = d.addNode("Sink");
  const addon = d.addAddon(sink.uid, "Tap");
  const id = d.nodes.get(sink.uid).addons[0].id;
  assert.ok(addon !== null && id);
  assert.equal(d.connect(source.uid, "y", sink.uid, `${id}.x`).ok, true, "an int output fits the addon's float input");
  assert.equal(d.connect(source.uid, "y", sink.uid, `${id}.label`).ok, false, "a wrong type is refused for an addon's input too");
  assert.equal(d.connect(source.uid, "y", sink.uid, `${id}.nope`).ok, false, "and so is an input the addon does not have");
});

test("an incorporated part belongs to one host: wiring it elsewhere moves it", () => {
  const shapes = {
    Part: { inputs: [], outputs: [port("part", "Clutch", { incorporated: true })], events_in: [], events_out: [] },
    Host: { inputs: [port("slot:clutch", "Clutch")], outputs: [], events_in: [], events_out: [] },
  };
  const d = new GraphDoc({ shapeOf: (node) => shapes[node.class_name] || null });
  const part = d.addNode("Part"), first = d.addNode("Host"), second = d.addNode("Host");
  assert.ok(d.connect(part.uid, "part", first.uid, "slot:clutch").ok);
  assert.ok(d.isIncorporation(d.edges[0]));
  assert.equal(d.connect(part.uid, "part", second.uid, "slot:clutch").replaced.length, 1);
  assert.deepEqual(d.edges.map((e) => e.to_node), [second.uid]);
});
