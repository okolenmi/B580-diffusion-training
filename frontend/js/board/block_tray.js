/* board/block_tray.js -- the panel beside a board in edit mode: what can still be added to it, searchable and grouped, and the grid's
   column count. What is offered is decided by tray.js; a page that offers more (an app's cards of its own) puts it `above` the search. */

import { h } from "../lib/dom.js";
import { matches } from "../lib/search.js";
import { MAX_COLUMNS } from "./grid.js";
import { buildAvailable } from "./tray.js";

/** One line of the tray: what it adds, and on the right whether it can be added. */
export const trayItem = (label, tag, attrs) => h("button", { class: "bd-tray-item", type: "button", ...attrs },
  h("span", { text: label }), h("span", { class: "bd-tray-tag", text: tag }));

export class BlockTray {
  /**
   * @param {{title: string, columnsLabel: string, above?: Node[], onAdd: (ref: object) => void, onColumns: (n: number) => void,
   *   onSection?: (nodeId: string) => void}} options  `onSection` offers a whole node's settings at once.
   */
  constructor({ title, columnsLabel, above = [], onAdd, onColumns, onSection = null }) {
    this.onAdd = onAdd;
    this.onSection = onSection;
    this.offer = null;
    this.advanced = h("input", { type: "checkbox", onchange: () => this.#draw() });
    this.search = h("input", { class: "cfg-input bd-tray-search", type: "search", placeholder: "Search…", "aria-label": "Search what can be added", oninput: () => this.#draw() });
    this.list = h("div", { class: "bd-tray-list" });
    this.columns = h("input", { type: "number", min: "1", max: String(MAX_COLUMNS), "aria-label": "Grid columns", onchange: () => {
      const n = Math.max(1, Math.min(MAX_COLUMNS, parseInt(this.columns.value, 10) || this.shownColumns));
      this.showColumns(n);
      onColumns(n);
    } });
    this.el = h("aside", { class: "bd-tray", hidden: true, "aria-label": title },
      h("div", { class: "bd-tray-head" }, h("strong", { text: title }), h("label", { class: "bd-adv" }, this.advanced, " advanced")),
      ...above, this.search, this.list, h("div", { class: "bd-tray-foot" }, `${columnsLabel} `, this.columns));
  }

  showColumns(n) {
    this.shownColumns = n;
    this.columns.value = String(n);
  }

  /**
   * Offer what `modules` has for a board holding `blocks`. `displaysOnly` leaves the settings out (a board that only watches);
   * `first` are lines of the page's own, above the groups.
   */
  show(modules, blocks, { displaysOnly = false, first = [] } = {}) {
    this.offer = { modules, blocks, displaysOnly, first };
    this.#draw();
  }

  #draw() {
    if (!this.offer) return;
    const { modules, blocks, displaysOnly, first } = this.offer;
    const query = this.search.value.trim();
    const groups = buildAvailable(modules, blocks, { showAdvanced: this.advanced.checked })
      .map((g) => ({ ...g, items: g.items.filter((i) => (!displaysOnly || i.kind === "display") && matches(`${i.label} ${g.title} ${i.sub}`, query)) }))
      .filter((g) => g.items.length);
    const open = new Map([...this.list.querySelectorAll("details")].map((d) => [d.dataset.key, d.open]));
    this.list.replaceChildren(...first, ...(groups.length
      ? groups.map((g) => this.#group(g, open.get(g.key) ?? (g.scope === "graph" || groups.length <= 3 || !!query)))
      : [h("div", { class: "bd-tray-empty", text: query ? "Nothing matches." : "Nothing more to add." })]));
  }

  #group(g, open) {
    const section = this.onSection && g.scope === "node" && g.items.some((i) => i.kind === "field" && !i.placed && !i.advanced)
      ? h("button", { class: "bd-tray-item bd-tray-form", type: "button", title: "Add this node's settings as one section of cards",
        onclick: () => this.onSection(g.key.slice("node:".length)) }, "All settings as a section")
      : null;
    const kinds = ["display", "field"].flatMap((kind) => {
      const items = g.items.filter((i) => i.kind === kind);
      if (!items.length) return [];
      return [h("div", { class: "bd-tray-cap", text: kind === "display" ? "Live views" : "Settings" }),
        ...items.map((it) => trayItem(it.label, it.placed ? "added" : it.advanced ? "advanced" : "+",
          { disabled: it.placed, title: it.sub || it.label, onclick: () => this.onAdd(it.ref) }))];
    });
    const details = h("details", { "data-key": g.key }, h("summary", { text: g.title }), section, ...kinds);
    details.open = open;
    return details;
  }
}
