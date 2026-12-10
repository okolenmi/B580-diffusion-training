import { test } from "node:test";
import assert from "node:assert/strict";
import { LiveStreams } from "../js/board/live.js";

function fake() {
  const opened = [];
  const open = (path, handlers) => {
    const src = { path, handlers, closed: false, close() { this.closed = true; } };
    opened.push(src);
    return src;
  };
  return { opened, live: new LiveStreams({ open, now: () => 1234 }) };
}
const tick = () => new Promise((r) => setImmediate(r));
const msg = (src, bus, obj) => src.handlers.onMessage({ data: JSON.stringify({ bus, frame: obj }) });

test("every stream rides one multiplexed connection; it closes with the last subscriber", async () => {
  const { opened, live } = fake();
  const a = live.acquire("node:t", () => {});
  const b = live.acquire("node:t", () => {});
  live.acquire("graph:run", () => {});
  await tick();
  assert.equal(opened.length, 1);
  assert.ok(opened[0].path.startsWith("/api/v1/monitor/stream?"));
  assert.ok(decodeURIComponent(opened[0].path).includes("ids=node:t") && decodeURIComponent(opened[0].path).includes("ids=graph:run"));
  assert.strictEqual(a.state, b.state);
  a.release(); a.release();                       // releasing twice is harmless
  assert.equal(opened[0].closed, false);
  b.release();
  await tick();                                    // the wanted set shrank: reopen without node:t
  assert.equal(opened[0].closed, true);
  assert.equal(opened.length, 2);
  assert.ok(!decodeURIComponent(opened[1].path).includes("node:t"));
  assert.deepEqual(live.openIds, ["graph:run"]);
});

test("frames route by bus to their listeners; foreign buses and ignored frames do not notify; errors mark disconnected", async () => {
  const { opened, live } = fake();
  let n1 = 0, n2 = 0;
  const a = live.acquire("s", () => n1++);
  live.acquire("s", () => n2++);
  await tick();
  const src = opened[0];
  msg(src, "s", { type: "connected" });
  msg(src, "other", { step: 9, loss: 9 });
  msg(src, "s", { step: 1, loss: 2 });
  msg(src, "s", { type: "mystery" });
  assert.deepEqual([n1, n2], [2, 2]);
  assert.equal(a.state.rows.length, 1);
  assert.equal(a.state.rows[0].at, 1234);
  src.handlers.onError();
  assert.equal(a.state.conn, "disconnected");
  assert.equal(n1, 3);
});

test("re-acquiring after the last release starts a fresh, empty stream", async () => {
  const { opened, live } = fake();
  const a = live.acquire("s", () => {});
  await tick();
  msg(opened[0], "s", { step: 1, loss: 2 });
  a.release();
  await tick();
  const b = live.acquire("s", () => {});
  await tick();
  assert.equal(opened.length, 2);
  assert.equal(b.state.rows.length, 0);
});

test("closeAll closes everything", async () => {
  const { opened, live } = fake();
  live.acquire("a", () => {}); live.acquire("b", () => {});
  await tick();
  live.closeAll();
  await tick();
  assert.ok(opened.every((s) => s.closed));
  assert.deepEqual(live.openIds, []);
});

test("a scope points the open streams at one run's own copy, keeping the shared state objects", async () => {
  const { opened, live } = fake();
  const a = live.acquire("node:t", () => {});
  await tick();
  msg(opened[0], "node:t", { type: "connected" });
  msg(opened[0], "node:t", { step: 1, loss: 2 });
  assert.equal(a.state.rows.length, 1);
  live.setScope(7);
  await tick();
  assert.equal(opened[0].closed, true);
  assert.ok(decodeURIComponent(opened[1].path).includes("ids=run:7:node:t"));
  assert.equal(a.state.rows.length, 0);              // refilled by the server's replay
  assert.equal(a.state.conn, "connecting");
  live.setScope(7);
  await tick();
  assert.equal(opened.length, 2);                    // same scope: nothing reconnects
  live.setScope(null);
  await tick();
  assert.ok(decodeURIComponent(opened[2].path).includes("ids=node:t"));
  live.acquire("graph:run", () => {});
  await tick();
  assert.ok(decodeURIComponent(opened[3].path).includes("ids=graph:run"));
});

test("a stream acquired again keeps the state object a display was built around, refilled from the replay", async () => {
  const { opened, live } = fake();
  const first = live.acquire("node:t", () => {});
  await tick();
  msg(opened[0], "node:t", { step: 1, loss: 0.5 });
  assert.equal(first.state.rows.length, 1);
  first.release();
  await tick();
  assert.equal(first.state.rows.length, 0, "released: emptied, and not connected");
  assert.equal(first.state.conn, "disconnected");
  assert.deepEqual(live.openIds, []);
  const again = live.acquire("node:t", () => {});
  await tick();
  assert.strictEqual(again.state, first.state, "the same object, so a display built on it still follows the stream");
  assert.equal(again.state.conn, "connecting");
  msg(opened[opened.length - 1], "node:t", { step: 1, loss: 0.5 });
  assert.equal(first.state.rows.length, 1, "what the replay sends reaches the display's own state");
});

test("changing the scope leaves a released stream closed", async () => {
  const { opened, live } = fake();
  live.acquire("node:t", () => {}).release();
  live.setScope(9);
  await tick();
  assert.deepEqual(live.openIds, []);
  assert.ok(opened.every((s) => s.closed) || !opened.some((s) => decodeURIComponent(s.path).includes("run:9")));
});
