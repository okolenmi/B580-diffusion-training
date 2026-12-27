/* datasets/toolbar.js -- the strip above the mosaic: search, caption filter, which caption to show, tile size,
   and what is selected. */

import { h } from "../lib/dom.js";
import { CHANNELS } from "./client.js";
import { icon } from "../lib/icons.js";
import { fmtCount, plural } from "../lib/format.js";
import { readText, writeText } from "../lib/storage.js";
import { Choice } from "../lib/choice.js";
import { channelChoice } from "./channels.js";
import { Delayed } from "../lib/delayed.js";

const SIZE_MIN = 110;
const SIZE_MAX = 320;
const MODES = [
  ["balanced", "Balanced", "Pictures of every shape get about the same area; the order on screen follows the import order loosely"],
  ["rows", "Rows", "Rows of one height, strictly in import order; wide pictures come out bigger than tall ones"],
];

const remembered = (key, fallback) => ({ get: () => readText(key, fallback), set: (value) => writeText(key, String(value)) });
const sizeStore = remembered("datasets.size", "180");
const modeStore = remembered("datasets.layout", "balanced");

export class Toolbar {
  /** @param {import("./library_state.js").LibraryState} state  @param {import("./mosaic.js").Mosaic} mosaic */
  constructor(root, state, mosaic) {
    this.state = state;
    this.search = h("input", { type: "search", class: "tb-search", placeholder: "Search…", title: "Search captions and file names", spellcheck: false, "aria-label": "Search captions and file names" });
    const typed = new Delayed(() => state.setView({ q: this.search.value.trim() }), 280);
    this.search.addEventListener("input", () => typed.restart());
    this.missing = h("select", { class: "tb-select", "aria-label": "Caption filter", onchange: () => state.setView({ missing: this.missing.value }) },
      h("option", { value: "", text: "All images" }),
      ...CHANNELS.map((c) => h("option", { value: c, text: `Without ${c} caption` })));
    this.channels = channelChoice(state, { label: "Caption shown", hint: (c) => `Show and edit the ${c} caption` });
    this.size = h("input", { type: "range", class: "tb-size", min: SIZE_MIN, max: SIZE_MAX, step: 10, "aria-label": "Tile size", title: "Tile size" });
    this.size.value = sizeStore.get();
    mosaic.size = Number(this.size.value);
    this.size.addEventListener("input", () => { mosaic.setSize(Number(this.size.value)); sizeStore.set(this.size.value); });
    this.mode = new Choice(MODES.map(([id, label, title]) => ({ id, label, title })),
      { className: "seg", itemClass: "seg-btn", label: "Layout", onPick: (id) => this.setMode(id) });
    this.mosaic = mosaic;
    this.setMode(MODES.some(([id]) => id === modeStore.get()) ? modeStore.get() : "balanced", false);
    this.count = h("span", { class: "tb-count" });
    this.picked = h("span", { class: "tb-picked", hidden: true });
    root.append(
      h("div", { class: "tb-search-wrap" }, icon("search", 15), this.search),
      this.missing, this.channels.el, this.mode.el,
      h("label", { class: "tb-size-wrap" }, icon("image", 13), this.size, icon("image", 18)),
      h("span", { class: "tb-gap" }), this.picked, this.count);
    for (const type of ["items", "selection", "summary"]) state.addEventListener(type, () => this.sync());
    this.sync();
  }

  setMode(id, apply = true) {
    this.mode.select(id);
    modeStore.set(id);
    if (apply) this.mosaic.setMode(id);
    else this.mosaic.mode = id;
  }

  sync() {
    const { state } = this;
    this.missing.value = state.view.missing;
    if (document.activeElement !== this.search) this.search.value = state.view.q;
    const filtered = state.view.q || state.view.missing;
    this.count.textContent = filtered ? `${fmtCount(state.total)} match` : plural(state.total, "image");
    this.count.hidden = state.selection.size > 0;
    this.picked.replaceChildren();
    this.picked.hidden = state.selection.size === 0;
    if (state.selection.size) {
      this.picked.append(`${fmtCount(state.selection.size)} of ${fmtCount(state.total)} selected`,
        state.selection.size < state.total ? h("button", { class: "link", text: "Select all", onclick: () => state.selectAll() }) : "",
        h("button", { class: "link", text: "Clear", onclick: () => state.clearSelection() }));
    }
  }
}
