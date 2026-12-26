/* The page code imports one way only (docs/internals/frontend.md, "Code layout"). */

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../js");
const MAY_IMPORT = { lib: ["lib"], board: ["lib", "board"], console: ["lib", "console"] };

const filesUnder = (folder) => readdirSync(folder, { withFileTypes: true }).flatMap((entry) =>
  entry.isDirectory() ? filesUnder(join(folder, entry.name)) : entry.name.endsWith(".js") ? [join(folder, entry.name)] : []);

test("lib imports only lib; board and console only themselves and lib", () => {
  for (const [layer, allowed] of Object.entries(MAY_IMPORT)) {
    for (const file of filesUnder(join(ROOT, layer))) {
      for (const [, spec] of readFileSync(file, "utf8").matchAll(/(?:from\s+|import\s*\(\s*|^import\s+)"(\.[^"]+)"/gm)) {
        const target = relative(ROOT, resolve(dirname(file), spec)).split("/")[0];
        assert.ok(allowed.includes(target), `${relative(ROOT, file)} imports ${spec}`);
      }
    }
  }
});
