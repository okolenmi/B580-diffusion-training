/* lib/menu.js -- the actions behind one button, for what is not used often enough to stand on the page. The items are asked for
   each time it opens, so they are never out of date; arrows move between them. */

import { h } from "./dom.js";
import { icon } from "./icons.js";
import { Popover } from "./popover.js";

/** @typedef {{label: string, onPick: () => void, glyph?: string, title?: string, danger?: boolean}} MenuItem */

export class Menu extends Popover {
  /** @param {HTMLElement} button  @param {() => MenuItem[]} items  @param {{up?: boolean}} [how] */
  constructor(button, items, how = {}) {
    super(button, { ...how, className: "menu" });
    this.items = items;
    this.panel.setAttribute("role", "menu");
    button.setAttribute("aria-haspopup", "menu");
    this.panel.addEventListener("beforetoggle", (e) => { if (e.newState === "open") this.fill(); });
    this.panel.addEventListener("keydown", (e) => this.key(e));
  }

  fill() {
    this.panel.replaceChildren(...this.items().map((item) => h("button",
      { type: "button", role: "menuitem", class: `menu-item${item.danger ? " danger" : ""}`, title: item.title, onclick: () => { this.close(); item.onPick(); } },
      item.glyph ? icon(item.glyph, 14) : "", item.label)));
  }

  toggled(open) {
    super.toggled(open);
    if (open) this.panel.firstElementChild?.focus();
  }

  key(event) {
    const items = [...this.panel.children];
    const at = items.indexOf(document.activeElement);
    const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: items.length - 1 }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    items[(to + items.length) % items.length]?.focus();
  }
}
