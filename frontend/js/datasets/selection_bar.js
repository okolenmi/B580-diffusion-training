/* datasets/selection_bar.js -- the strip under the mosaic while something is selected: how much, and everything that can be done
   with exactly those images. */

import { h } from "../lib/dom.js";
import { fmtCount } from "../lib/format.js";
import { icon } from "../lib/icons.js";
import { Menu } from "../lib/menu.js";
import { promptDialog } from "../lib/dialog.js";

export class SelectionBar {
  /** @param {import("./library_state.js").LibraryState} state
   *  @param {{onCaption: (ask: object) => void, onExport: (ask: object) => void, onRemove: () => void}} hooks */
  constructor(root, state, hooks) {
    this.root = root;
    this.state = state;
    const button = (glyph, label, onclick, kind = "btn-secondary") => h("button", { type: "button", class: `btn btn-small ${kind}`, onclick }, icon(glyph, 14), label);
    this.count = h("span", { class: "sel-count" });
    this.all = h("button", { type: "button", class: "link", text: "Select all", onclick: () => state.selectAll() });
    this.sets = new Menu(button("plus", "Add to set", null), () => [
      ...state.setNames().map((name) => ({ label: name, onPick: () => state.addToSet(state.selection.list(), name) })),
      { label: "New set…", glyph: "plus", onPick: () => this.newSet() },
    ], { up: true });
    this.leave = button("x", "", () => state.removeFromSet(state.selection.list(), state.view.set));
    root.append(this.count, this.all,
      h("button", { type: "button", class: "link", text: "Clear", onclick: () => state.clearSelection() }),
      h("span", { class: "sel-gap" }),
      button("sparkle", "Caption…", () => hooks.onCaption({ kind: "selection" })),
      this.sets.el, this.leave,
      button("layers", "Export…", () => hooks.onExport({ kind: "selection" })),
      button("trash", "Remove", () => hooks.onRemove(), "btn-kill"));
    for (const type of ["selection", "items", "summary"]) state.addEventListener(type, () => this.sync());
    this.sync();
  }

  async newSet() {
    const ids = this.state.selection.list();
    const name = (await promptDialog({ title: "Name the new set", ok: "Add" }))?.trim();
    if (name) await this.state.addToSet(ids, name);
  }

  sync() {
    const { selection, total, view } = this.state;
    this.root.hidden = selection.size === 0;
    if (!selection.size) return this.sets.close();
    this.count.textContent = `${fmtCount(selection.size)} of ${fmtCount(total)} selected`;
    this.all.hidden = selection.size >= total;
    this.leave.hidden = view.set === "all";
    this.leave.replaceChildren(icon("x", 14), `Take out of “${view.set}”`);
  }
}
