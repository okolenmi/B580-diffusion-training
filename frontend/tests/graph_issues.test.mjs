/* graph issues: which problems belong to which card and tab, and the checker that keeps the list current after edits. */
import { test } from "node:test";
import assert from "node:assert/strict";
import { GraphChecker, groupByNode, tabOf } from "../js/graph/issues.js";

const issue = (node_id, severity, param = null, extra = {}) => ({ node_id, severity, code: "x", message: `${severity} ${param}`, param, ...extra });
const shape = { inputs: [{ name: "lr", required: true, field: true, type: "float" }, { name: "mask", required: false, field: false, type: "Thing" }] };
const node = { uid: "n1", layout: {}, addons: [{ id: "a1" }] };

test("issues are grouped per node, errors first; an issue without a node belongs to none", () => {
  const by = groupByNode([issue("n1", "warning"), issue("n2", "error"), issue("n1", "error"), issue(null, "error")]);
  assert.deepEqual([...by.keys()], ["n1", "n2"]);
  assert.deepEqual(by.get("n1").map((i) => i.severity), ["error", "warning"]);
});

test("an issue's tab: the addon's own, an addon's parameter, an optional input, a plain field, or none for the node as a whole", () => {
  assert.equal(tabOf(issue("n1", "error", "a1"), shape, node), "addons");
  assert.equal(tabOf(issue("n1", "error", "a1.start"), shape, node), "addons");
  assert.equal(tabOf(issue("n1", "error", "mask"), shape, node), "optional");
  assert.equal(tabOf(issue("n1", "error", "lr"), shape, node), "main");
  assert.equal(tabOf(issue("n1", "error"), shape, node), null);
});

test("the checker waits for a pause after the last edit and shows the newest answer only", async () => {
  const shown = [];
  const answers = [];
  const request = () => new Promise((resolve) => answers.push(resolve));
  const doc = { nodes: new Map([["n1", {}]]), runPayload: () => ({}) };
  const checker = new GraphChecker({ doc, onResult: (list) => shown.push(list), request, wait: 5 });
  checker.refreshLater();
  checker.refreshLater();
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(answers.length, 1, "two quick edits are one request");
  const first = checker.refresh();
  const second = checker.refresh();
  assert.equal(answers.length, 3);
  answers[2]({ issues: [issue("n1", "error", "a1")] });
  answers[1]({ issues: [] });
  await Promise.all([first, second]);
  assert.deepEqual(shown.map((l) => l.length), [1], "the older answer, arriving late, is dropped");
});

test("an empty graph has no issues and asks nothing; a failed request leaves the last list", async () => {
  const shown = [];
  let asked = 0;
  const doc = { nodes: new Map(), runPayload: () => ({}) };
  const checker = new GraphChecker({ doc, onResult: (l) => shown.push(l), request: async () => { asked++; throw new Error("down"); } });
  await checker.refresh();
  assert.deepEqual(shown, [[]]);
  assert.equal(asked, 0);
  doc.nodes.set("n1", {});
  await checker.refresh();
  assert.equal(shown.length, 1, "nothing new is shown when the request fails");
});
