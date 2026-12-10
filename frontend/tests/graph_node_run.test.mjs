/* node run state: what the followed run's streams say about each node, as the cards draw it. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { NodeRunState } from "../js/graph/node_run.js";

function harness() {
  const sources = new Map();
  const changed = [];
  let resets = 0;
  const open = (id, onMessage) => { const source = { onMessage, closed: false, close() { this.closed = true; } }; sources.set(id, source); return source; };
  const state = new NodeRunState({ onChange: (uid) => changed.push(uid), onReset: () => { resets++; }, open });
  const send = (id, frame) => sources.get(id).onMessage(JSON.stringify(frame));
  return { state, sources, changed, send, resets: () => resets };
}

test("a followed run opens its state and task streams, scoped to the run; following none closes them", () => {
  const h = harness();
  h.state.follow(7);
  assert.deepEqual([...h.sources.keys()].sort(), ["run:7:graph:run", "run:7:task"]);
  h.state.follow(null);
  assert.ok([...h.sources.values()].every((s) => s.closed));
  assert.equal(h.state.of("a"), null);
});

test("a node is running from its state frame, with its task's progress as the fraction, and done when it finishes", () => {
  const h = harness();
  h.state.follow(1);
  assert.equal(h.state.of("enc"), null);
  h.send("run:1:graph:run", { kind: "node_state", uid: "enc", state: "running" });
  assert.deepEqual(h.state.of("enc"), { state: "running", label: "", fraction: null });
  h.send("run:1:task", { node: "enc", title: "Encoding", state: "progress", done: 25, total: 100, seconds: 1 });
  assert.deepEqual(h.state.of("enc"), { state: "running", label: "Encoding 25%", fraction: 0.25 });
  h.send("run:1:graph:run", { kind: "node_state", uid: "enc", state: "done" });
  assert.deepEqual(h.state.of("enc"), { state: "done", label: "", fraction: 1 });
  assert.ok(h.changed.includes("enc"));
});

test("a running node with steps (a trainer) is followed on its own stream, which is closed when it ends", () => {
  const h = harness();
  h.state.follow(2);
  h.send("run:2:graph:run", { kind: "node_state", uid: "tr", state: "running" });
  assert.ok(h.sources.has("run:2:node:tr"));
  h.send("run:2:node:tr", { step: 30, total: 120, loss: 0.1 });
  assert.deepEqual(h.state.of("tr"), { state: "running", label: "step 30/120", fraction: 0.25 });
  h.send("run:2:graph:run", { kind: "node_state", uid: "tr", state: "failed" });
  assert.equal(h.sources.get("run:2:node:tr").closed, true);
  assert.equal(h.state.of("tr").state, "failed");
});

test("a stream that connects again is replayed from its start, so what it taught is dropped first", () => {
  const h = harness();
  h.state.follow(3);
  h.send("run:3:graph:run", { kind: "node_state", uid: "a", state: "running" });
  h.send("run:3:graph:run", { type: "connected" });
  assert.equal(h.state.of("a"), null);
});

test("finish settles a node still marked running (a hard stop sends no terminal frame) and leaves terminal states alone", () => {
  const h = harness();
  h.state.follow(6);
  h.send("run:6:graph:run", { kind: "node_state", uid: "tr", state: "running" });
  h.send("run:6:graph:run", { kind: "node_state", uid: "enc", state: "done" });
  h.state.finish();
  assert.equal(h.state.of("tr").state, "skipped");
  assert.equal(h.sources.get("run:6:node:tr").closed, true);
  assert.equal(h.state.of("enc").state, "done");
  assert.ok(h.changed.includes("tr"));
});

test("frames of a run that is no longer followed are ignored", () => {
  const h = harness();
  h.state.follow(4);
  const old = h.sources.get("run:4:graph:run");
  h.state.follow(5);
  old.onMessage(JSON.stringify({ kind: "node_state", uid: "a", state: "running" }));
  assert.equal(h.state.of("a"), null);
  assert.equal(h.resets(), 2);
});
