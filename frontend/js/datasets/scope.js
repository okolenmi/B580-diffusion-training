/* datasets/scope.js -- which images an operation works on: the ones selected, the ones the page shows (a set, or what the search
   and the caption filter leave), or the whole dataset. Every dialog that acts on images offers them the same way. */

import { h } from "../lib/dom.js";
import { fmtCount } from "../lib/format.js";
import { Choice } from "../lib/choice.js";

/**
 * What an operation can be done to right now, the most specific first. A choice with no image in it is left out, so an empty
 * list of ids never reads as "everything".
 * @param {{picked: string[], view: {set: string, q: string, missing: string}, shown: string[], total: number}} page
 *   `shown` are the ids of the whole view, loaded or not.
 * @returns {{kind: string, label: string, count: number, body: object, options: {set: string, only: string}}[]}
 *   `body` names the images to the datasets API, `options` to a graph that reads the library.
 */
export function scopesOf({ picked, view, shown, total }) {
  const scopes = [];
  const add = (kind, label, count, body, set, ids) => scopes.push({ kind, label, count, body, options: { set, only: ids.join(" ") } });
  if (picked.length) add("selection", "Selected", picked.length, { ids: picked }, "all", picked);
  const filtered = Boolean(view.q || view.missing);
  if ((filtered || view.set !== "all") && shown.length) {
    const body = { set: view.set, query: view.q, missing: view.missing };
    if (filtered) add("view", "Shown", shown.length, body, "all", shown);
    else add("view", `Set “${view.set}”`, shown.length, body, view.set, []);
  }
  add("all", "Whole dataset", total, {}, "all", []);
  return scopes;
}

/** The "Which images" field of a dialog. `value` is the chosen scope. */
export class ScopeChoice {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(state, onChange = () => {}) {
    this.state = state;
    this.onChange = onChange;
    this.value = null;
    this.box = h("div");
    this.el = h("div", "field", h("span", { text: "Which images" }), this.box);
  }

  /** Offer what the page has right now, with `kind` chosen if it is offered, else the most specific. */
  offer(kind = "") {
    const { selection, view, ids, summary } = this.state;
    this.scopes = scopesOf({ picked: selection.list(), view, shown: ids, total: summary?.images ?? 0 });
    this.choice = new Choice(this.scopes.map((s) => ({ id: s.kind, label: [s.label, h("span", "scope-n", fmtCount(s.count))] })),
      { className: "seg seg-fill", itemClass: "seg-btn", label: "Which images", onPick: (id) => this.pick(id) });
    this.box.replaceChildren(this.choice.el);
    this.pick(this.scopes.some((s) => s.kind === kind) ? kind : this.scopes[0].kind);
  }

  pick(kind) {
    this.value = this.scopes.find((s) => s.kind === kind);
    this.choice.select(kind);
    this.onChange();
  }
}
