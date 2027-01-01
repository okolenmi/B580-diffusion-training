/* datasets/toolbar.js -- the strip above the mosaic: what to look for, which caption to show, and how the pictures are laid out. */

import { h } from "../lib/dom.js";
import { icon } from "../lib/icons.js";
import { fmtCount, plural } from "../lib/format.js";
import { readText, writeText } from "../lib/storage.js";
import { Choice } from "../lib/choice.js";
import { Popover } from "../lib/popover.js";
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
    this.mosaic = mosaic;
    this.search = h("input", { type: "search", class: "tb-search", placeholder: "Search…", title: "Search captions and file names", spellcheck: false, "aria-label": "Search captions and file names" });
    const typed = new Delayed(() => state.setView({ q: this.search.value.trim() }), 280);
    this.search.addEventListener("input", () => typed.restart());
    this.missing = h("select", { class: "tb-select", "aria-label": "Caption filter", onchange: () => state.setView({ missing: this.missing.value }) },);
    this.channels = channelChoice(state, { label: "Caption shown", hint: (c) => `Show and edit the ${c} caption` });
    this.count = h("span", { class: "tb-count" });
    this.reset = h("button", { type: "button", class: "link", text: "Show all", onclick: () => state.setView({ q: "", missing: "" }) });
    root.append(
      h("div", { class: "tb-search-wrap" }, icon("search", 15), this.search),
      this.missing, this.channels.el,
      h("span", { class: "tb-gap" }), this.count, this.reset, this.layoutButton());
    for (const type of ["shapes", "items", "summary"]) state.addEventListener(type, () => this.sync());
    this.sync();
  }

  /** Layout and tile size: set once and left alone, so behind one button. */
  layoutButton() {
    const size = h("input", { type: "range", class: "tb-size", min: SIZE_MIN, max: SIZE_MAX, step: 10, "aria-label": "Tile size" });
    size.value = sizeStore.get();
    this.mosaic.size = Number(size.value);
    size.addEventListener("input", () => { this.mosaic.setSize(Number(size.value)); sizeStore.set(size.value); });
    this.mode = new Choice(MODES.map(([id, label, title]) => ({ id, label, title })),
      { className: "seg seg-fill", itemClass: "seg-btn", label: "Layout", onPick: (id) => this.setMode(id) });
    this.setMode(MODES.some(([id]) => id === modeStore.get()) ? modeStore.get() : "balanced", false);
    const view = new Popover(h("button", { type: "button", class: "btn btn-secondary btn-small", title: "Layout and tile size", "aria-label": "Layout and tile size" }, icon("sliders", 15)), { className: "tb-view" });
    view.panel.append(this.mode.el, h("label", { class: "tb-size-wrap" }, icon("image", 13), size, icon("image", 18)));
    return view.el;
  }

  setMode(id, apply = true) {
    this.mode.select(id);
    modeStore.set(id);
    if (apply) this.mosaic.setMode(id);
    else this.mosaic.mode = id;
  }

  sync() {
    const { state } = this;
    const names = state.channels();
    if (String(names) !== this.filterFor) {
      this.filterFor = String(names);
      this.missing.replaceChildren(h("option", { value: "", text: "Any captions" }), ...names.map((c) => h("option", { value: c, text: `Without ${c} caption` })));
    }
    this.missing.value = state.view.missing;
    if (document.activeElement !== this.search) this.search.value = state.view.q;
    const filtered = Boolean(state.view.q || state.view.missing);
    this.count.textContent = filtered ? `${fmtCount(state.total)} match` : plural(state.total, "image");
    this.reset.hidden = !filtered;
  }
}
