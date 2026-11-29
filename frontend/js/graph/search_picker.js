/* ---------------------------------------------------------------------------
   graph/search_picker.js -- pick one name out of a long list: a search box over a scrolling list of matches.

   Typing narrows the list to the names that hold every word (typed words are marked in the names); ↑ ↓ move along it, Enter picks,
   Esc closes. Only the first `limit` matches are drawn, and a line under the list says how many more there are, so a folder of
   thousands stays quick. Holding Shift while picking keeps the picker open, to add several in a row.

   It knows nothing about what the names are: the caller gives `load()` (the names), `describe(name)` (a short title and a dimmer detail)
   and `pick(name)`. First user: the adapter list; any node that offers files can use it.
   --------------------------------------------------------------------------- */

import { filterNames, markParts, wordsOf } from "../lib/search.js";

const make = (tag, className, attrs = {}) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  Object.assign(node, attrs);
  return node;
};

/** `text` with the typed words in <mark>. */
function marked(text, words) {
  const span = make("span", "sp-text");
  for (const part of markParts(text, words)) span.append(part.hit ? make("mark", "", { textContent: part.text }) : document.createTextNode(part.text));
  return span;
}

export class SearchPicker {
  /**
   * @param {{placeholder?: string, load: () => Promise<string[]>|string[], describe: (name: string) => {title: string, detail?: string},
   *          pick: (name: string) => void, skip?: () => string[], limit?: number, empty?: string}} options
   */
  constructor({ placeholder = "Search…", load, describe, pick, skip = () => [], limit = 200, empty = "Nothing found" }) {
    this.loadNames = load;
    this.describe = describe;
    this.pickName = pick;
    this.skip = skip;
    this.limit = limit;
    this.emptyText = empty;
    this.names = null;
    this.failed = false;
    this.shown = [];
    this.active = -1;

    this.el = make("div", "sp");
    this.el.hidden = true;
    this.input = make("input", "cfg-input sp-input", { type: "search", placeholder });
    this.input.setAttribute("role", "combobox");
    this.input.setAttribute("aria-expanded", "true");
    this.list = make("div", "sp-list");
    this.list.setAttribute("role", "listbox");
    this.foot = make("div", "sp-foot");
    this.el.append(this.input, this.list, this.foot);

    this.input.addEventListener("input", () => this.draw());
    this.input.addEventListener("keydown", (e) => this._key(e));
  }

  get isOpen() { return !this.el.hidden; }

  toggle() { if (this.isOpen) this.close(); else this.open(); }

  async open() {
    this.el.hidden = false;
    this.draw();
    this.input.focus();
    if (this.names !== null) return;
    try {
      this.names = [...(await Promise.resolve(this.loadNames()))];
    } catch {
      this.names = [];
      this.failed = true;
    }
    this.draw();
  }

  close() {
    this.el.hidden = true;
    this.input.value = "";
  }

  /** Draw again from the typed words (also after the caller's `skip` changed). */
  draw() {
    if (this.names === null) {
      this.list.replaceChildren(make("div", "sp-note", { textContent: "Loading…" }));
      this.foot.textContent = "";
      return;
    }
    const words = wordsOf(this.input.value);
    const { shown, total } = filterNames(this.names, this.input.value, { skip: this.skip(), limit: this.limit });
    this.shown = shown;
    this.active = shown.length ? Math.min(Math.max(this.active, 0), shown.length - 1) : -1;
    if (!shown.length) {
      this.list.replaceChildren(make("div", "sp-note", { textContent: this.failed ? "The list is unavailable." : this.names.length ? "Nothing matches" : this.emptyText }));
      this.foot.textContent = "";
      return;
    }
    this.list.replaceChildren(...shown.map((name, i) => this._item(name, i, words)));
    this.foot.textContent = total > shown.length ? `Showing ${shown.length} of ${total}: type more to narrow it` : `${total} found · Shift keeps this open`;
    this._mark();
  }

  _item(name, index, words) {
    const { title, detail } = this.describe(name);
    const item = make("button", "sp-item", { type: "button", title: name });
    item.setAttribute("role", "option");
    item.append(marked(title, words));
    if (detail) item.append(make("small", "sp-detail", { textContent: detail }));
    item.addEventListener("mouseenter", () => { this.active = index; this._mark(false); });
    item.addEventListener("click", (e) => this._choose(name, e.shiftKey));
    return item;
  }

  _mark(scroll = true) {
    [...this.list.children].forEach((node, i) => {
      node.classList.toggle("is-active", i === this.active);
      node.setAttribute("aria-selected", String(i === this.active));
    });
    if (scroll) this.list.children[this.active]?.scrollIntoView({ block: "nearest" });
  }

  _choose(name, keepOpen) {
    this.pickName(name);
    if (keepOpen) { this.active = Math.min(this.active, Math.max(0, this.shown.length - 2)); this.draw(); this.input.focus(); } else this.close();
  }

  _key(e) {
    if (e.key === "Escape") { e.stopPropagation(); this.close(); return; }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (this.shown.length) this.active = (this.active + (e.key === "ArrowDown" ? 1 : -1) + this.shown.length) % this.shown.length;
      this._mark();
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (this.shown[this.active]) this._choose(this.shown[this.active], e.shiftKey);
    }
  }
}
