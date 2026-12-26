/* lib/csv.js -- the CSV the monitor page and the board's charts export. */

import assert from "node:assert/strict";
import test from "node:test";

import { toCsv } from "../js/lib/csv.js";

test("a column per key in first-seen order, a gap stays empty, text is quoted", () => {
  const csv = toCsv([{ step: 1, loss: 0.5, note: 'a,"b"' }, { step: 2, loss: null, extra: 7 }, { step: 3, loss: NaN, extra: {} }]);
  assert.equal(csv, 'step,loss,note,extra\n1,0.5,"a,""b""",\n2,,,7\n3,,,\n');
});
