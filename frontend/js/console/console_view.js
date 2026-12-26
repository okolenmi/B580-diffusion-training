/* The lines of the system console: draws the journal's entries (time, who said it, what), keeps the view at the newest line unless the person
   scrolled up to read, and filters. Clearing hides what is shown now; the history stays on the server. The window around it (dragging, docking) is shell.js. */

import { h } from "../lib/dom.js";
import { DEFAULT_FILTER, FILTERS, asText, problemCount, stamp, visible } from "./journal_model.js";
import { copyText } from "../lib/export.js";

const MAX_DRAWN = 500;
const STORE = "shell.console.view.v1";

function remembered() {
  try { return JSON.parse(localStorage.getItem(STORE) || "{}"); } catch { return {}; }
}

export class ConsoleView {
  /** `parts`: {lines, filter (a select), clear, copy} elements; `onUnread(n)` hears how many warnings and errors came in while `isOpen()` was false. */
  constructor(parts, { isOpen, onUnread = () => {} }) {
    this.parts = parts;
    this.isOpen = isOpen;
    this.onUnread = onUnread;
    this.entries = [];
    const saved = remembered();
    this.filter = FILTERS[saved.filter] ? saved.filter : DEFAULT_FILTER;
    this.clearedTo = Number.isInteger(saved.clearedTo) ? saved.clearedTo : 0;
    this.unread = 0;
    for (const [name, { label }] of Object.entries(FILTERS)) parts.filter.append(new Option(label, name));
    parts.filter.value = this.filter;
    parts.filter.onchange = () => { this.filter = parts.filter.value; this.#keep(); this.draw(); };
    parts.clear.onclick = () => { this.#clear(); };
    parts.copy.onclick = () => this.#copy();
  }

  /** The window was opened: what came in meanwhile is now seen. */
  seen() {
    this.unread = 0;
    this.onUnread(0);
    this.parts.lines.scrollTop = this.parts.lines.scrollHeight;
  }

  /** A batch from the journal client. */
  add(batch, { initial = false, reset = false } = {}) {
    if (reset) this.entries = [];
    const numbers = batch.filter((e) => e.seq !== null).map((e) => e.seq);
    if (numbers.length && Math.max(...numbers) < this.clearedTo) { this.clearedTo = 0; this.#keep(); } // a journal numbered below the mark is a new one: nothing in it was cleared
    this.entries.push(...batch);
    if (this.entries.length > 2 * MAX_DRAWN) this.entries.splice(0, this.entries.length - 2 * MAX_DRAWN);
    if (initial) { this.draw(); return; }
    const shown = visible(batch, this.filter, this.clearedTo);
    const lines = this.parts.lines;
    const stuck = lines.scrollHeight - lines.scrollTop - lines.clientHeight < 28;
    for (const entry of shown) lines.append(this.#line(entry));
    while (lines.children.length > MAX_DRAWN) lines.firstElementChild.remove();
    if (stuck) lines.scrollTop = lines.scrollHeight;
    if (!this.isOpen()) { this.unread += problemCount(shown); this.onUnread(this.unread); }
  }

  draw() {
    const lines = this.parts.lines;
    const shown = visible(this.entries, this.filter, this.clearedTo).slice(-MAX_DRAWN);
    lines.replaceChildren(...(shown.length ? shown.map((e) => this.#line(e)) : [this.#empty()]));
    lines.scrollTop = lines.scrollHeight;
  }

  #empty() {
    const why = this.clearedTo || this.filter !== DEFAULT_FILTER ? "Nothing to show here (cleared or filtered)." : "Nothing has happened yet.";
    return h("div", "console-line info", why);
  }

  #line(entry) {
    // Text nodes only, never markup: entries carry file paths, prompts and error text.
    return h("div", `console-line ${entry.level}`,
      h("span", "cl-time", stamp(entry.at)), h("span", "cl-src", entry.source), h("span", "cl-text", entry.text));
  }

  #clear() {
    const numbered = this.entries.filter((e) => e.seq !== null).map((e) => e.seq);
    this.clearedTo = numbered.length ? Math.max(...numbered) : this.clearedTo;
    this.entries = []; // lines of this page that never reached the journal (no number) go too: they have no place in the history to be hidden by a mark
    this.#keep();
    this.draw();
  }

  async #copy() {
    const text = visible(this.entries, this.filter, this.clearedTo).map((e) => asText(e)).join("\n");
    this.parts.copy.textContent = (await copyText(text)) ? "Copied" : "Not copied";
    setTimeout(() => { this.parts.copy.textContent = "Copy"; }, 1200);
  }

  #keep() {
    try { localStorage.setItem(STORE, JSON.stringify({ filter: this.filter, clearedTo: this.clearedTo })); } catch { /* a convenience only */ }
  }
}
