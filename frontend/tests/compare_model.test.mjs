// The Compare page's reckoning: the grid it draws, the blind rounds (random order and sides, only what can be voted on) and what a score allows one to say.
import { test } from "node:test";
import assert from "node:assert/strict";
import { allSteps, blindQueue, chanceOfSplit, pictureUrl, plotModel, rowLabel, tally, verdict } from "../js/lib/compare_model.js";

const picture = (folder, id) => ({ id, folder, file: `${id}.png` });
const row = (prompt, vote = null, pictures = [picture("a", `${prompt}1`), picture("b", `${prompt}2`)]) =>
  ({ prompt, negative: "", seed: 4, strength: 1, vote, pictures });
const view = (rows) => ({ columns: [{ folder: "a", steps: [0, 100], step: 100 }, { folder: "b", steps: [100, 50], step: 100 }], rows, differing: [] });

test("the grid has a column for every run and a row for every subject", () => {
  const model = plotModel(view([row("cat"), row("dog", null, [null, picture("b", "d")])]));
  assert.deepEqual(model.columns.map((c) => c.label), ["a · step 100", "b · step 100"]);
  assert.equal(model.rows[1].cells[0], null);
  assert.equal(new Set(model.rows.map((r) => r.key)).size, 2);
  assert.equal(rowLabel({ prompt: "", seed: 1, strength: -1 }), "(empty prompt) · seed 1 · strength -1");
  assert.deepEqual(allSteps(view([])), [0, 50, 100]);
  assert.match(pictureUrl("out put", picture("s/a", "x")), /root=out\+put&folder=s%2Fa&file=x.png&id=x$/);
});

test("a blind session asks only about open pairs, and either run may be on either side", () => {
  const rows = [row("cat"), row("dog", "dog1"), row("fox", null, [picture("a", "f"), null])];
  const left = blindQueue(view(rows), () => 0.1);
  assert.equal(left.length, 1);
  assert.deepEqual([left[0].left.folder, left[0].right.folder], ["a", "b"]);
  assert.deepEqual([blindQueue(view(rows), () => 0.9)[0].left.folder], ["b"]);
});

test("votes are counted by the run they went to", () => {
  assert.deepEqual(tally(view([row("cat", "cat1"), row("dog", "dog2"), row("fox", ""), row("owl"), row("bee", null, [null, null])])),
    { first: 1, second: 1, neither: 1, voted: 3, total: 4 });
});

test("a score is only called real when chance would rarely give it", () => {
  assert.equal(chanceOfSplit(0, 0), 1);
  assert.equal(chanceOfSplit(5, 5), 1);
  assert.ok(Math.abs(chanceOfSplit(5, 0) - 0.0625) < 1e-9);
  assert.match(verdict(5, 0), /easily be chance: .*6%/);
  assert.match(verdict(14, 2), /Unlikely to be chance.*less than 1%/);
  assert.match(verdict(0, 0), /No picture/);
});
