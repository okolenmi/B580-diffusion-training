/* ---------------------------------------------------------------------------
   graph/draft.js -- the canvas outlives a reload: the open document is kept
   in this browser (debounced) and restored on the next visit. Saved graphs
   live in the library; this is only "what was on the canvas".
   --------------------------------------------------------------------------- */

import { GRAPH_FORMAT } from "./doc.js";
import { readJson, forget, writeJson } from "../lib/storage.js";

const KEY = "g2.draft.v1";

export function readDraft(storage = globalThis.localStorage) {
  const kept = readJson(KEY, null, storage);
  return kept && kept.format === GRAPH_FORMAT && Array.isArray(kept.nodes) && kept.nodes.length ? kept : null;
}

export class DraftSaver {
  constructor(doc, { storage = globalThis.localStorage, wait = 800, timers = { set: (fn, ms) => setTimeout(fn, ms), clear: (id) => clearTimeout(id) } } = {}) {
    this.doc = doc;
    this.storage = storage;
    this.wait = wait;
    this.timers = timers;
    this._timer = null;
    this._held = false;
    doc.on("change", () => this.notify());
  }

  /** While held nothing is kept: the canvas shows something that is not the user's own work (a frozen run). */
  hold(on) {
    if (on && this._timer) this.flush(); // an edit still waiting for its save must not be lost
    this._held = on;
  }

  notify() {
    if (this._held) return;
    if (this._timer) this.timers.clear(this._timer);
    this._timer = this.timers.set(() => this.flush(), this.wait);
  }

  flush() {
    if (this._held) return;
    if (this._timer) this.timers.clear(this._timer);
    this._timer = null;
    if (!this.doc.nodes.size) forget(KEY, this.storage);
    else writeJson(KEY, this.doc.toJSON(), this.storage);
  }
}
