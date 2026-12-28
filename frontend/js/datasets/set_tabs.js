/* datasets/set_tabs.js -- the dataset's sets as tabs over the mosaic. A set is a named subset a run can train on; dropping
   selected images on a tab adds them to it. The tab being looked at carries the actions on its set. */

import { h } from "../lib/dom.js";
import { errText } from "../lib/errors.js";
import { DRAG_TYPE } from "./mosaic.js";
import { fmtCount } from "../lib/format.js";
import { confirmDialog } from "../lib/dialog.js";
import { icon } from "../lib/icons.js";
import { Menu } from "../lib/menu.js";

export class SetTabs {
  /** @param {import("./library_state.js").LibraryState} state */
  constructor(root, state) {
    this.state = state;
    this.root = root;
    this.drawn = "";
    state.addEventListener("summary", () => this.draw());
    state.addEventListener("shapes", () => this.draw());
  }

  /** Nothing to switch between until there is a set, so no row then. */
  draw() {
    if (!this.state.summary) return;
    const { sets } = this.state.summary;
    const key = JSON.stringify([sets, this.state.view.set]);
    if (key === this.drawn) return;
    this.drawn = key;
    const names = Object.keys(sets).sort((a, b) => (a === "all" ? -1 : b === "all" ? 1 : a.localeCompare(b)));
    this.root.hidden = names.length < 2;
    this.root.replaceChildren(...names.map((n) => this.tab(n, sets[n])));
  }

  tab(name, count) {
    const active = this.state.view.set === name;
    const tab = h("button", { class: `settab${active ? " active" : ""}`, role: "tab", "aria-selected": String(active), onclick: () => this.state.setView({ set: name }) },
      h("span", { class: "settab-name", text: name === "all" ? "All images" : name }), h("span", { class: "settab-n", text: fmtCount(count) }));
    if (name === "all") return tab;
    this.dropTarget(tab, name);
    if (!active) return tab;
    const more = h("button", { type: "button", class: "settab-more", title: `Set ${name}`, "aria-label": `Actions on set ${name}` }, icon("more", 14));
    const menu = new Menu(more, () => [{ label: "Delete set…", glyph: "trash", danger: true, onPick: () => this.remove(name) }]);
    return h("span", "settab-group", tab, menu.el);
  }

  async remove(name) {
    if (await confirmDialog({ title: `Delete set “${name}”?`, text: "The images stay in the dataset; only the grouping goes." })) await this.state.deleteSet(name);
  }

  dropTarget(tab, name) {
    tab.addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes(DRAG_TYPE)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; tab.classList.add("drop"); } });
    tab.addEventListener("dragleave", () => tab.classList.remove("drop"));
    tab.addEventListener("drop", async (e) => {
      e.preventDefault();
      tab.classList.remove("drop");
      try { await this.state.addToSet(JSON.parse(e.dataTransfer.getData(DRAG_TYPE)), name); } catch (err) { this.state.note(errText(err), "error"); }
    });
  }
}
