/* lib/csv.js -- the monitor page's session export. */

import assert from "node:assert/strict";
import test from "node:test";

import { toCsv } from "../js/lib/csv.js";

test("CSV columns are the union of keys in first-seen order; missing cells stay empty and quoting is applied", () => {
  const csv = toCsv([{ step: 1, loss: 0.5 }, { step: 2, note: 'a,"b"' }]);
  assert.equal(csv, 'step,loss,note\n1,0.5,\n2,,"a,""b"""');
});
